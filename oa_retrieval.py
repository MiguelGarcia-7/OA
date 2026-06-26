from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import math
import re
import hashlib
import numpy as np


@dataclass
class OARetrievalConfig:
    """
    Configuración del motor OA/RAG adaptativo.

    Cambios clave de esta versión:
    - pool_dense sube a 60.
    - pool_total_fused sube a 120.
    - min_delta_residual sube a 0.008.
    - rerank_top_n ya no recorta a 40; mantiene hasta 120 por defecto.
    - si residual_final > alert_residual, se ejecuta recuperación expandida.
    """
    pool_dense: int = 60
    pool_sparse: int = 60
    pool_hyde: int = 30
    pool_total_fused: int = 120
    rrf_k: int = 60
    rerank_top_n: int = 120
    top_k_min: int = 1
    top_k_max: int = 6
    lambda_relevance: float = 0.85
    redundancy_penalty: float = 0.25
    min_delta_residual: float = 0.008
    target_residual: float = 0.60
    alert_residual: float = 0.70
    max_redundancy_cosine: float = 0.88
    reject_non_positive_score: bool = True
    aspect_threshold: float = 0.85
    evidence_required_for_aspect: bool = True
    aspect_saturation_cap_per_chunk: float = 0.80

    # Recuperación expandida automática.
    enable_expanded_retrieval: bool = True
    expanded_pool_dense: int = 90
    expanded_pool_sparse: int = 90
    expanded_pool_hyde: int = 50
    expanded_pool_total_fused: int = 150
    expanded_rerank_top_n: int = 150

    # Pesos score_OA.
    score_w_relevance: float = 0.55
    score_w_delta_residual: float = 0.20
    score_w_aspect_coverage: float = 0.15
    score_w_redundancy: float = 0.10


DEFAULT_OA_CONFIG = OARetrievalConfig()


ASPECT_TEMPLATES = {
    "conceptual": "conceptos principales, definiciones, ideas centrales y relaciones teóricas de: {query}",
    "procedimental": "procesos, pasos, métodos, procedimientos y funcionamiento de: {query}",
    "evidencia": "evidencia, fundamentos, argumentos, resultados y soporte documental de: {query}",
    "ejemplo": "ejemplos educativos, aplicaciones, casos o situaciones prácticas de: {query}",
    "evaluacion": "criterios de evaluación, calidad, comparación, limitaciones e implicaciones de: {query}",
}

VALID_ASPECTS = tuple(ASPECT_TEMPLATES.keys())
SEMANTIC_DEDUP_THRESHOLD = 0.95


# ============================================================
# Utilidades vectoriales
# ============================================================

def as_float32_vector(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError("Se esperaba un vector 1D.")
    return arr


def as_float32_matrix(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("Se esperaba una matriz 2D.")
    return arr


def safe_norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v) + 1e-12)


def normalize_vector(v: np.ndarray) -> np.ndarray:
    v = as_float32_vector(v)
    return v / safe_norm(v)


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    u = normalize_vector(u)
    v = normalize_vector(v)
    return float(np.dot(u, v))


def vector_projection(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = as_float32_vector(u)
    v = as_float32_vector(v)
    denom = float(np.dot(v, v)) + 1e-12
    scale = float(np.dot(u, v)) / denom
    return scale * v


def ild_cosine(selected_embs: np.ndarray) -> float:
    if selected_embs is None or len(selected_embs) < 2:
        return 0.0

    E = selected_embs / (np.linalg.norm(selected_embs, axis=1, keepdims=True) + 1e-12)
    distances = []

    for i in range(len(E)):
        for j in range(i + 1, len(E)):
            distances.append(1.0 - float(np.dot(E[i], E[j])))

    return float(np.mean(distances)) if distances else 0.0


def redundancy_stats(selected_embs: np.ndarray) -> Dict[str, float]:
    """
    Calcula redundancia sobre todos los pares seleccionados.

    Se reporta la media de |cosine| para evitar falsos ceros cuando hay
    similitudes negativas o cancelaciones por promedio. Así, la redundancia
    media solo será 0 si todas las similitudes pareadas son exactamente 0
    o si hay menos de dos embeddings válidos.
    """
    if selected_embs is None:
        return {
            "mean_redundancy_cosine": 0.0,
            "max_redundancy_cosine": 0.0,
            "redundancy_pairwise_count": 0,
            "redundancy_all_pairwise_zero": True,
        }

    E = np.asarray(selected_embs, dtype=np.float32)
    if E.ndim != 2 or len(E) < 2:
        return {
            "mean_redundancy_cosine": 0.0,
            "max_redundancy_cosine": 0.0,
            "redundancy_pairwise_count": 0,
            "redundancy_all_pairwise_zero": True,
        }

    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
    sims = []

    for i in range(len(E)):
        for j in range(i + 1, len(E)):
            sims.append(float(np.dot(E[i], E[j])))

    abs_sims = [abs(x) for x in sims]
    all_zero = all(abs(x) <= 1e-12 for x in sims) if sims else True

    return {
        "mean_redundancy_cosine": float(np.mean(abs_sims)) if abs_sims else 0.0,
        "max_redundancy_cosine": float(np.max(abs_sims)) if abs_sims else 0.0,
        "redundancy_pairwise_count": int(len(sims)),
        "redundancy_all_pairwise_zero": bool(all_zero),
    }

def minmax_normalize(values: Sequence[float]) -> List[float]:
    if not values:
        return []

    arr = np.array(values, dtype=np.float32)
    v_min = float(np.min(arr))
    v_max = float(np.max(arr))

    if abs(v_max - v_min) < 1e-12:
        return [1.0 for _ in values]

    return [float((v - v_min) / (v_max - v_min)) for v in arr]


# ============================================================
# Multi-query / sparse fallback / HyDE determinista
# ============================================================

def tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-záéíóúñü0-9\s]", " ", text)
    return [t for t in text.split() if len(t) > 2]


def generate_multi_queries(query: str, custom_queries: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    query = (query or "").strip() or "contenido central del documento"
    generated = {aspect: template.format(query=query) for aspect, template in ASPECT_TEMPLATES.items()}

    if custom_queries:
        for key, value in custom_queries.items():
            if key in generated and value and value.strip():
                generated[key] = value.strip()

    return generated


def generate_hyde_queries(query: str) -> Dict[str, str]:
    """
    HyDE determinista sin llamada extra al LLM.

    Genera pseudo-respuestas hipotéticas por aspecto. No añade dependencias ni costo,
    pero introduce un canal de recuperación distinto al query literal.
    """
    query = (query or "").strip() or "contenido central del documento"
    return {
        "hyde_conceptual": f"Una explicación conceptual adecuada sobre {query} incluiría definiciones, ideas centrales, relaciones teóricas y conceptos clave.",
        "hyde_procedimental": f"Una respuesta procedimental sobre {query} describiría pasos, procesos, mecanismos de funcionamiento y métodos aplicados.",
        "hyde_evidencia": f"Una fundamentación sobre {query} presentaría argumentos, evidencia, resultados, criterios de soporte y justificación académica.",
        "hyde_ejemplo": f"Un ejemplo educativo sobre {query} mostraría una aplicación concreta, caso práctico, escenario didáctico o situación de uso.",
        "hyde_evaluacion": f"Una evaluación crítica sobre {query} analizaría calidad, límites, implicaciones, comparación y criterios de valoración.",
    }


# ============================================================
# Ranking y fusión
# ============================================================

def dense_rank_chunks(
    query_emb: np.ndarray,
    chunks: Sequence[str],
    embs: np.ndarray,
    pool_k: int,
    aspect: str = "conceptual",
    source_group: str = "dense_subqueries",
) -> List[Dict[str, Any]]:
    embs = as_float32_matrix(embs)
    query_emb = as_float32_vector(query_emb)

    sims = np.array([cosine_similarity(query_emb, e) for e in embs], dtype=np.float32)
    k = max(1, min(int(pool_k), len(chunks)))
    idx = np.argsort(-sims)[:k]

    ranking = []
    for rank, i in enumerate(idx, start=1):
        ranking.append({
            "chunk_id": int(i),
            "document_id": int(i),
            "text": chunks[int(i)],
            "embedding": embs[int(i)],
            "score": float(sims[int(i)]),
            "rank": rank,
            "source": f"{source_group}:{aspect}",
            "source_group": source_group,
            "aspects": {aspect},
            "aspect": aspect,
        })

    return ranking


def sparse_rank_chunks(
    query: str,
    chunks: Sequence[str],
    pool_k: int,
    aspect: str = "sparse",
    source_group: str = "sparse_subqueries",
) -> List[Dict[str, Any]]:
    q_terms = tokenize(query)
    if not q_terms:
        return []

    q_set = set(q_terms)
    scores = []

    for chunk in chunks:
        c_terms = tokenize(chunk)
        if not c_terms:
            score = 0.0
        else:
            c_set = set(c_terms)
            overlap = len(q_set & c_set)
            coverage = overlap / (len(q_set) + 1e-12)
            density = overlap / (math.sqrt(len(c_terms)) + 1e-12)
            score = 0.70 * coverage + 0.30 * density
        scores.append(score)

    scores = np.array(scores, dtype=np.float32)
    k = max(1, min(int(pool_k), len(chunks)))
    idx = np.argsort(-scores)[:k]

    ranking = []
    for rank, i in enumerate(idx, start=1):
        if float(scores[int(i)]) <= 0:
            continue
        ranking.append({
            "chunk_id": int(i),
            "document_id": int(i),
            "text": chunks[int(i)],
            "embedding": None,
            "score": float(scores[int(i)]),
            "rank": rank,
            "source": f"{source_group}:{aspect}",
            "source_group": source_group,
            "aspects": {aspect},
            "aspect": aspect,
        })

    return ranking


def reciprocal_rank_fusion(rankings: Sequence[Sequence[Dict[str, Any]]], k: int = 60) -> List[Dict[str, Any]]:
    """
    Fusión RRF con deduplicación por document_id/chunk_id.

    Además de score RRF global, acumula contribución por fuente y por aspecto
    para que la selección adaptativa pueda medir cobertura gradual, no solo
    cobertura binaria.
    """
    fused: Dict[Any, Dict[str, Any]] = {}

    for ranking in rankings:
        for local_rank, item in enumerate(ranking, start=1):
            doc_id = item.get("document_id", item.get("chunk_id"))
            if doc_id is None:
                continue

            rank = int(item.get("rank", local_rank))
            rrf_score = 1.0 / (float(k) + float(rank))
            aspect = item.get("aspect")
            source_group = item.get("source_group", "unknown")

            if doc_id not in fused:
                fused[doc_id] = {
                    **item,
                    "document_id": doc_id,
                    "chunk_id": item.get("chunk_id", doc_id),
                    "rrf_score": 0.0,
                    "sources": [],
                    "source_groups": {},
                    "aspects": set(),
                    "aspect_rrf": {},
                    "raw_scores": [],
                }

            fused[doc_id]["rrf_score"] += rrf_score
            fused[doc_id]["sources"].append(item.get("source", "unknown"))
            fused[doc_id]["raw_scores"].append(float(item.get("score", 0.0)))
            fused[doc_id]["source_groups"][source_group] = fused[doc_id]["source_groups"].get(source_group, 0) + 1

            aspects = item.get("aspects", set())
            if not isinstance(aspects, set):
                aspects = set(aspects) if aspects else set()

            # "original" es fuente de recuperación, no aspecto semántico.
            valid_aspects = {asp for asp in aspects if asp in VALID_ASPECTS}

            for asp in valid_aspects:
                fused[doc_id]["aspects"].add(asp)
                fused[doc_id]["aspect_rrf"][asp] = fused[doc_id]["aspect_rrf"].get(asp, 0.0) + rrf_score

            if aspect in VALID_ASPECTS:
                fused[doc_id]["aspects"].add(aspect)
                fused[doc_id]["aspect_rrf"][aspect] = fused[doc_id]["aspect_rrf"].get(aspect, 0.0) + rrf_score

            if not fused[doc_id].get("text") and item.get("text"):
                fused[doc_id]["text"] = item.get("text")
            if fused[doc_id].get("embedding") is None and item.get("embedding") is not None:
                fused[doc_id]["embedding"] = item.get("embedding")

    ranked = list(fused.values())
    ranked.sort(key=lambda x: x.get("rrf_score", 0.0), reverse=True)
    return ranked


def source_group_counts(rankings: Sequence[Sequence[Dict[str, Any]]]) -> Dict[str, int]:
    counts = {
        "dense_original": 0,
        "dense_subqueries": 0,
        "sparse_original": 0,
        "sparse_subqueries": 0,
        "hyde": 0,
    }
    for ranking in rankings:
        for item in ranking:
            group = item.get("source_group", "unknown")
            counts[group] = counts.get(group, 0) + 1
    return counts



def source_retrieval_audit(rankings: Sequence[Sequence[Dict[str, Any]]]) -> Dict[str, Dict[str, int]]:
    """
    Audita qué aporta cada fuente antes de RRF/dedup.

    Métricas por fuente:
    - candidates_returned
    - unique_chunk_ids_returned
    - overlap_with_dense_original
    - new_unique_candidates_added
    """
    source_order = [
        "dense_original",
        "dense_subqueries",
        "sparse_original",
        "sparse_subqueries",
        "hyde",
    ]

    ids_by_source = {group: [] for group in source_order}

    for ranking in rankings:
        for item in ranking:
            group = item.get("source_group", "unknown")
            if group not in ids_by_source:
                ids_by_source[group] = []
            ids_by_source[group].append(int(item.get("chunk_id", item.get("document_id", -1))))

    dense_original_ids = {i for i in ids_by_source.get("dense_original", []) if i >= 0}
    cumulative = set()
    audit = {}

    for group in source_order:
        raw_ids = [i for i in ids_by_source.get(group, []) if i >= 0]
        unique_ids = set(raw_ids)
        overlap = len(unique_ids & dense_original_ids) if group != "dense_original" else len(unique_ids)
        new_ids = unique_ids - cumulative

        audit[group] = {
            "candidates_returned": int(len(raw_ids)),
            "unique_chunk_ids_returned": int(len(unique_ids)),
            "overlap_with_dense_original": int(overlap),
            "new_unique_candidates_added": int(len(new_ids)),
        }

        cumulative.update(unique_ids)

    return audit

def attach_candidate_embeddings(candidates: List[Dict[str, Any]], embs: np.ndarray, chunks: Sequence[str]) -> List[Dict[str, Any]]:
    embs = as_float32_matrix(embs)
    enriched = []

    for cand in candidates:
        cid = int(cand.get("chunk_id", cand.get("document_id")))
        if cid < 0 or cid >= len(chunks):
            continue

        item = dict(cand)
        item["chunk_id"] = cid
        item["document_id"] = cand.get("document_id", cid)
        item["text"] = cand.get("text") or chunks[cid]
        item["embedding"] = embs[cid]
        enriched.append(item)

    return enriched


def normalize_aspect_scores(candidates: List[Dict[str, Any]]) -> None:
    """
    Normaliza scores por aspecto válido en [0, 1].
    Nunca incluye "original", porque original es fuente, no aspecto.
    """
    max_by_aspect: Dict[str, float] = {aspect: 0.0 for aspect in VALID_ASPECTS}

    for cand in candidates:
        for aspect, value in cand.get("aspect_rrf", {}).items():
            if aspect in VALID_ASPECTS:
                max_by_aspect[aspect] = max(max_by_aspect.get(aspect, 0.0), float(value))

    for cand in candidates:
        aspect_scores = {}
        for aspect in VALID_ASPECTS:
            value = float((cand.get("aspect_rrf") or {}).get(aspect, 0.0))
            denom = max_by_aspect.get(aspect, 0.0)
            score = 0.0 if denom <= 1e-12 else value / denom
            aspect_scores[aspect] = max(0.0, min(1.0, float(score)))

        cand["aspect_scores"] = aspect_scores
        cand["aspects"] = {a for a, s in aspect_scores.items() if s > 0.0}


def text_hash_for_dedup(text: str) -> str:
    normalized = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def deduplicate_by_text_hash(candidates: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    seen = set()
    kept = []
    removed = 0

    for cand in candidates:
        h = text_hash_for_dedup(str(cand.get("text", "")))
        cand["text_hash"] = h
        if h in seen:
            removed += 1
            continue
        seen.add(h)
        kept.append(cand)

    return kept, removed


def semantic_deduplicate_after_rrf(
    candidates: List[Dict[str, Any]],
    threshold: float = SEMANTIC_DEDUP_THRESHOLD,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Deduplicación semántica posterior a RRF, nunca antes de fusionar rankings.
    Usa threshold conservador 0.95 para evitar eliminar diversidad útil.
    """
    kept: List[Dict[str, Any]] = []
    kept_embs: List[np.ndarray] = []
    removed = 0

    for cand in candidates:
        emb = cand.get("embedding")
        if emb is None:
            kept.append(cand)
            continue

        emb = normalize_vector(np.asarray(emb, dtype=np.float32))
        is_duplicate = False

        for prev in kept_embs:
            if cosine_similarity(emb, prev) >= threshold:
                is_duplicate = True
                break

        if is_duplicate:
            removed += 1
            continue

        kept.append(cand)
        kept_embs.append(emb)

    return kept, removed


def source_group_unique_counts(candidates: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {
        "dense_original_unique": 0,
        "dense_subqueries_unique": 0,
        "sparse_original_unique": 0,
        "sparse_subqueries_unique": 0,
        "hyde_unique": 0,
    }

    for cand in candidates:
        groups = cand.get("source_groups", {})
        for group in groups.keys():
            key = f"{group}_unique"
            if key in counts:
                counts[key] += 1

    return counts


def prepare_fused_candidates(
    query: str,
    query_emb_main: np.ndarray,
    query_embs_by_aspect: Dict[str, np.ndarray],
    hyde_embs_by_aspect: Dict[str, np.ndarray],
    chunks: Sequence[str],
    embs: np.ndarray,
    config: OARetrievalConfig = DEFAULT_OA_CONFIG,
    include_sparse: bool = True,
    include_hyde: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rankings: List[List[Dict[str, Any]]] = []

    # Dense original: fuente, no aspecto.
    rankings.append(
        dense_rank_chunks(
            query_emb=query_emb_main,
            chunks=chunks,
            embs=embs,
            pool_k=config.pool_dense,
            aspect="original",
            source_group="dense_original",
        )
    )

    # Dense subqueries por aspecto válido.
    for aspect, q_emb in query_embs_by_aspect.items():
        rankings.append(
            dense_rank_chunks(
                query_emb=q_emb,
                chunks=chunks,
                embs=embs,
                pool_k=config.pool_dense,
                aspect=aspect,
                source_group="dense_subqueries",
            )
        )

    if include_sparse:
        rankings.append(
            sparse_rank_chunks(
                query=query,
                chunks=chunks,
                pool_k=config.pool_sparse,
                aspect="original",
                source_group="sparse_original",
            )
        )

        subqueries = generate_multi_queries(query)
        for aspect, subquery in subqueries.items():
            rankings.append(
                sparse_rank_chunks(
                    query=subquery,
                    chunks=chunks,
                    pool_k=config.pool_sparse,
                    aspect=aspect,
                    source_group="sparse_subqueries",
                )
            )

    if include_hyde and config.pool_hyde > 0:
        for aspect, h_emb in hyde_embs_by_aspect.items():
            clean_aspect = aspect.replace("hyde_", "")
            rankings.append(
                dense_rank_chunks(
                    query_emb=h_emb,
                    chunks=chunks,
                    embs=embs,
                    pool_k=config.pool_hyde,
                    aspect=clean_aspect,
                    source_group="hyde",
                )
            )

    counts = source_group_counts(rankings)
    retrieval_audit = source_retrieval_audit(rankings)
    candidates_before_dedup = sum(len(r) for r in rankings)

    # RRF realiza deduplicación exacta por ID/chunk_id.
    fused_by_id = reciprocal_rank_fusion(rankings, k=config.rrf_k)
    exact_duplicate_removed_by_id = candidates_before_dedup - len(fused_by_id)

    # Adjuntamos embeddings antes de deduplicación por texto/semántica.
    fused_by_id = attach_candidate_embeddings(fused_by_id, embs=embs, chunks=chunks)

    unique_after_exact_id = len(fused_by_id)
    fused_by_text, exact_duplicate_removed_by_text_hash = deduplicate_by_text_hash(fused_by_id)
    unique_after_exact_text = len(fused_by_text)

    fused_semantic, semantic_duplicate_removed_by_cosine = semantic_deduplicate_after_rrf(
        fused_by_text,
        threshold=SEMANTIC_DEDUP_THRESHOLD,
    )
    unique_after_semantic = len(fused_semantic)

    normalize_aspect_scores(fused_semantic)

    rrf_values = [float(c.get("rrf_score", 0.0)) for c in fused_semantic]
    rrf_norm = minmax_normalize(rrf_values)

    for cand, rel in zip(fused_semantic, rrf_norm):
        cand["relevance"] = float(rel)

    unique_by_source_after_rrf = source_group_unique_counts(fused_semantic)

    fused = fused_semantic[: max(1, min(config.pool_total_fused, len(fused_semantic)))]

    warnings = []
    if len(chunks) <= config.pool_total_fused and len(fused_semantic) <= len(chunks):
        warnings.append({
            "type": "corpus_or_index_too_small",
            "message": (
                f"El corpus contiene {len(chunks)} chunks recuperables; "
                f"el pool fusionado no puede superar el tamaño real del índice."
            ),
        })

    info = {
        "num_rankings": len(rankings),
        "rankings_sizes": [len(r) for r in rankings],
        "source_counts": counts,
        "source_retrieval_audit": retrieval_audit,

        # Auditoría solicitada.
        "candidates_before_dedup": int(candidates_before_dedup),
        "unique_after_exact_dedup": int(unique_after_exact_text),
        "unique_after_semantic_dedup": int(unique_after_semantic),
        "unique_candidates_before_dedup": int(candidates_before_dedup),
        "unique_candidates_after_dedup": int(unique_after_semantic),

        "exact_duplicate_removed_by_id": int(exact_duplicate_removed_by_id),
        "exact_duplicate_removed_by_text_hash": int(exact_duplicate_removed_by_text_hash),
        "semantic_duplicate_removed_by_cosine": int(semantic_duplicate_removed_by_cosine),
        "semantic_dedup_threshold": float(SEMANTIC_DEDUP_THRESHOLD),

        "unique_after_exact_id": int(unique_after_exact_id),
        "unique_after_exact_text_hash": int(unique_after_exact_text),
        "unique_by_source_after_rrf": unique_by_source_after_rrf,

        "pool_fused_before_cap": int(unique_after_semantic),
        "pool_fused_after_cap": int(len(fused)),
        "pool_fused_used": int(len(fused)),
        "warnings": warnings,
    }

    return fused, info


# ============================================================
# Selección adaptativa
# ============================================================

def estimate_residual_update(
    residual: np.ndarray,
    candidate_emb: np.ndarray,
    lambda_relevance: float,
) -> Tuple[np.ndarray, float, float, float]:
    residual_before = safe_norm(residual)
    projection = vector_projection(residual, candidate_emb)
    updated = residual - float(lambda_relevance) * projection
    residual_after = safe_norm(updated)
    delta = max(0.0, residual_before - residual_after)
    return updated, delta, residual_before, residual_after


def has_aspect_textual_evidence(text: str, aspect: str) -> bool:
    """
    Evidencia textual ligera para evitar que un chunk marque todos los aspectos
    solo por similitud general. No es un clasificador; es una compuerta de
    auditoría conservadora.
    """
    text = (text or "").lower()
    keywords = {
        "conceptual": ["concepto", "defin", "teor", "idea", "principio", "marco", "noción", "concept"],
        "procedimental": ["proceso", "paso", "método", "metodo", "proced", "funciona", "implement", "oper", "workflow", "method"],
        "evidencia": ["evidencia", "resultado", "dato", "argument", "fundament", "soporte", "demuestra", "hallazgo", "evidence", "result"],
        "ejemplo": ["ejemplo", "caso", "aplicación", "aplicacion", "escenario", "práctic", "practic", "situación", "situation", "example"],
        "evaluacion": ["evalu", "criterio", "calidad", "limit", "compar", "implic", "riesgo", "valor", "assessment", "quality"],
    }
    return any(k in text for k in keywords.get(aspect, []))


def aspect_gain(
    candidate_scores: Dict[str, float],
    covered_scores: Dict[str, float],
    aspect_threshold: float = 0.85,
    candidate_text: str = "",
    evidence_required_for_aspect: bool = True,
    aspect_saturation_cap_per_chunk: float = 0.80,
) -> Tuple[float, Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float], List[str], List[str]]:
    """
    Cobertura incremental por subaspecto válido, normalizada en [0, 1].

    Fórmula:
        aspect_gain = mean(max(0, doc_aspect_score[a] - covered_score[a]))

    Reglas:
    - Solo considera aspectos válidos.
    - "original" no se considera aspecto.
    - Un chunk solo actualiza un aspecto si su score crudo supera `aspect_threshold`.
    - Si `evidence_required_for_aspect=True`, además debe existir evidencia textual mínima del aspecto.
    - `aspect_saturation_cap_per_chunk` evita que un solo chunk sature un aspecto completo.
    """
    threshold = max(0.0, min(1.0, float(aspect_threshold)))
    cap = max(0.0, min(1.0, float(aspect_saturation_cap_per_chunk)))

    before = {
        a: max(0.0, min(1.0, float(covered_scores.get(a, 0.0))))
        for a in VALID_ASPECTS
    }

    raw_doc_scores = {
        a: max(0.0, min(1.0, float(candidate_scores.get(a, 0.0))))
        for a in VALID_ASPECTS
    }

    doc_scores: Dict[str, float] = {}
    eligible_by_aspect: Dict[str, bool] = {}

    for aspect in VALID_ASPECTS:
        raw_score = raw_doc_scores[aspect]
        has_evidence = True
        if evidence_required_for_aspect and raw_score >= threshold:
            has_evidence = has_aspect_textual_evidence(candidate_text, aspect)

        eligible = raw_score >= threshold and has_evidence
        eligible_by_aspect[aspect] = bool(eligible)

        if eligible:
            score = min(raw_score, cap)
        else:
            # Mantener registro del score diagnóstico, pero no dejar que actualice cobertura.
            score = min(raw_score, max(0.0, threshold - 1e-4))

        doc_scores[aspect] = max(0.0, min(1.0, float(score)))

    after = dict(before)
    gain_by_aspect: Dict[str, float] = {}
    aspects_newly_improved: List[str] = []
    aspects_saturated: List[str] = []

    for aspect in VALID_ASPECTS:
        score = doc_scores[aspect]
        prev = before[aspect]

        if eligible_by_aspect[aspect] and score > prev:
            gain = max(0.0, score - prev)
            if gain > 1e-12:
                aspects_newly_improved.append(aspect)
            after[aspect] = max(prev, score)
        else:
            gain = 0.0

        if after[aspect] >= 0.999:
            aspects_saturated.append(aspect)

        gain_by_aspect[aspect] = float(gain)

    coverage = sum(gain_by_aspect.values()) / float(len(VALID_ASPECTS))
    coverage = max(0.0, min(1.0, float(coverage)))

    return coverage, before, doc_scores, gain_by_aspect, after, aspects_newly_improved, aspects_saturated

def adaptive_orthogonal_selection(
    query_emb: np.ndarray,
    candidates: Sequence[Dict[str, Any]],
    config: OARetrievalConfig = DEFAULT_OA_CONFIG,
    total_aspects: Optional[int] = None,
) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
    query_emb = normalize_vector(query_emb)
    residual = query_emb.copy()
    residual_initial = safe_norm(residual)

    remaining = [dict(c) for c in candidates]
    selected: List[Dict[str, Any]] = []
    covered_aspect_scores: Dict[str, float] = {}

    rejected_by_non_positive_score = 0
    rejected_by_redundancy = 0
    rejected_by_low_delta = 0
    trace: List[Dict[str, Any]] = []
    warnings: List[Dict[str, str]] = []

    if total_aspects is None:
        all_aspects = set()
        for c in remaining:
            all_aspects.update((c.get("aspect_scores") or {}).keys())
            aspects = c.get("aspects", set())
            if isinstance(aspects, set):
                all_aspects.update(aspects)
            elif isinstance(aspects, list):
                all_aspects.update(aspects)
        total_aspects = len(VALID_ASPECTS)

    while len(selected) < int(config.top_k_max):
        if safe_norm(residual) <= float(config.target_residual) and len(selected) >= int(config.top_k_min):
            break

        best_payload = None
        round_had_low_delta = False

        for cand in remaining:
            emb = cand.get("embedding")
            if emb is None:
                continue

            emb = normalize_vector(np.asarray(emb, dtype=np.float32))

            if selected:
                redundancy = max(
                    max(0.0, cosine_similarity(emb, np.asarray(prev["embedding"], dtype=np.float32)))
                    for prev in selected
                )
            else:
                redundancy = 0.0

            if redundancy > float(config.max_redundancy_cosine):
                rejected_by_redundancy += 1
                continue

            updated_residual, delta_residual, residual_before, residual_after = estimate_residual_update(
                residual=residual,
                candidate_emb=emb,
                lambda_relevance=config.lambda_relevance,
            )

            if delta_residual < float(config.min_delta_residual) and len(selected) >= int(config.top_k_min):
                rejected_by_low_delta += 1
                round_had_low_delta = True
                continue

            candidate_scores = cand.get("aspect_scores") or {}
            if not candidate_scores:
                aspects = cand.get("aspects", set())
                if not isinstance(aspects, set):
                    aspects = set(aspects) if aspects else set()
                candidate_scores = {a: 1.0 for a in aspects if a in VALID_ASPECTS}
            else:
                candidate_scores = {a: max(0.0, min(1.0, float(candidate_scores.get(a, 0.0)))) for a in VALID_ASPECTS}

            (
                coverage,
                covered_before,
                aspect_scores_doc,
                aspect_gain_by_aspect,
                covered_after,
                aspects_newly_improved,
                aspects_saturated,
            ) = aspect_gain(
                candidate_scores=candidate_scores,
                covered_scores=covered_aspect_scores,
                aspect_threshold=config.aspect_threshold,
                candidate_text=str(cand.get("text", "")),
                evidence_required_for_aspect=config.evidence_required_for_aspect,
                aspect_saturation_cap_per_chunk=config.aspect_saturation_cap_per_chunk,
            )

            relevance = float(cand.get("relevance", cand.get("score", cand.get("rrf_score", 0.0))))
            relevance = max(0.0, min(1.0, relevance))

            score_oa = (
                float(config.score_w_relevance) * relevance
                + float(config.score_w_delta_residual) * delta_residual
                + float(config.score_w_aspect_coverage) * coverage
                - float(config.score_w_redundancy) * redundancy
            )

            if config.reject_non_positive_score and score_oa <= 0.0:
                rejected_by_non_positive_score += 1
                continue

            payload = {
                "candidate": cand,
                "embedding": emb,
                "updated_residual": updated_residual,
                "score_oa": float(score_oa),
                "relevance": relevance,
                "delta_residual": float(delta_residual),
                "aspect_coverage": float(coverage),
                "redundancy": float(redundancy),
                "residual_before": float(residual_before),
                "residual_after": float(residual_after),
                "covered_before": covered_before,
                "aspect_scores_doc": aspect_scores_doc,
                "aspect_gain_by_aspect": aspect_gain_by_aspect,
                "covered_after": covered_after,
                "aspects_newly_improved": aspects_newly_improved,
                "aspects_saturated": aspects_saturated,
            }

            if best_payload is None or payload["score_oa"] > best_payload["score_oa"]:
                best_payload = payload

        if best_payload is None:
            if round_had_low_delta:
                warnings.append({
                    "type": "stop_low_delta",
                    "message": "La selección se detuvo porque los candidatos restantes no aportaban ganancia residual suficiente."
                })
            break

        selected_item = dict(best_payload["candidate"])
        selected_item["embedding"] = best_payload["embedding"]
        selected.append(selected_item)
        covered_aspect_scores = dict(best_payload["covered_after"])
        residual = best_payload["updated_residual"]

        trace.append({
            "step": len(selected),
            "chunk_id": int(selected_item.get("chunk_id", selected_item.get("document_id", -1))),
            "score_OA": float(best_payload["score_oa"]),
            "relevance": float(best_payload["relevance"]),
            "delta_residual": float(best_payload["delta_residual"]),
            "aspect_coverage": float(best_payload["aspect_coverage"]),
            "redundancy": float(best_payload["redundancy"]),
            "residual_norm_before": float(best_payload["residual_before"]),
            "residual_norm_after": float(best_payload["residual_after"]),
            "aspect_scores_before": dict(sorted(best_payload["covered_before"].items())),
            "aspect_scores_doc": dict(sorted(best_payload["aspect_scores_doc"].items())),
            "aspect_gain_by_aspect": dict(sorted(best_payload["aspect_gain_by_aspect"].items())),
            "aspect_scores_after": dict(sorted(best_payload["covered_after"].items())),
            "aspects_newly_improved": list(best_payload.get("aspects_newly_improved", [])),
            "aspects_saturated": list(best_payload.get("aspects_saturated", [])),
            "covered_score_before": dict(sorted(best_payload["covered_before"].items())),
            "covered_score_after": dict(sorted(best_payload["covered_after"].items())),
            "covered_aspects_before": dict(sorted(best_payload["covered_before"].items())),
            "covered_aspects_after": dict(sorted(best_payload["covered_after"].items())),
            "conceptual_score": float(best_payload["aspect_scores_doc"].get("conceptual", 0.0)),
            "procedimental_score": float(best_payload["aspect_scores_doc"].get("procedimental", 0.0)),
            "evidencia_score": float(best_payload["aspect_scores_doc"].get("evidencia", 0.0)),
            "ejemplo_score": float(best_payload["aspect_scores_doc"].get("ejemplo", 0.0)),
            "evaluacion_score": float(best_payload["aspect_scores_doc"].get("evaluacion", 0.0)),
        })

        selected_ids = {s.get("chunk_id") for s in selected}
        remaining = [c for c in remaining if c.get("chunk_id") not in selected_ids]

        if safe_norm(residual) <= float(config.target_residual) and len(selected) >= int(config.top_k_min):
            break

    selected_chunks = [str(s.get("text", "")) for s in selected]
    selected_embs = np.array([np.asarray(s.get("embedding"), dtype=np.float32) for s in selected], dtype=np.float32)
    residual_final = safe_norm(residual)

    if residual_final > float(config.alert_residual):
        warnings.append({
            "type": "high_residual",
            "message": (
                f"Residual final {residual_final:.4f} superior al umbral de alerta "
                f"{config.alert_residual:.4f}."
            )
        })

    red = redundancy_stats(selected_embs)

    metrics = {
        "sim_q_ctx_mean": float(np.mean([cosine_similarity(query_emb, e) for e in selected_embs])) if len(selected_embs) else 0.0,
        "ild_cosine": ild_cosine(selected_embs) if len(selected_embs) else 0.0,
        "mean_redundancy_cosine": red["mean_redundancy_cosine"],
        "max_redundancy_cosine": red["max_redundancy_cosine"],
        "redundancy_pairwise_count": red["redundancy_pairwise_count"],
        "redundancy_all_pairwise_zero": red["redundancy_all_pairwise_zero"],
        "residual_norm_initial": float(residual_initial),
        "residual_norm_final": float(residual_final),
        "lambda_value": float(config.lambda_relevance),
        "redundancy_penalty": float(config.redundancy_penalty),
        "pool_initial": int(config.pool_dense),
        "pool_fused": len(candidates),
        "top_k_final_adaptive": len(selected),
        "selected_count": len(selected),
        "top_k_max": int(config.top_k_max),
        "rejected_by_non_positive_score": int(rejected_by_non_positive_score),
        "rejected_by_redundancy": int(rejected_by_redundancy),
        "rejected_by_low_delta": int(rejected_by_low_delta),
        "covered_aspect_scores_final": dict(sorted(covered_aspect_scores.items())),
        "trace": trace,
        "warnings": warnings,
    }

    return selected_chunks, selected_embs, metrics


# ============================================================
# Baseline y pipeline completo
# ============================================================

def compute_baseline_dense_metrics(
    query_emb: np.ndarray,
    chunks: Sequence[str],
    embs: np.ndarray,
    k: int,
    lambda_value: float = 0.85,
) -> Dict[str, Any]:
    embs = as_float32_matrix(embs)
    query_emb = normalize_vector(query_emb)

    if len(chunks) == 0:
        return {}

    k = max(1, min(int(k), len(chunks)))
    sims = np.array([cosine_similarity(query_emb, e) for e in embs], dtype=np.float32)
    idx = np.argsort(-sims)[:k]
    selected_embs = embs[idx]
    selected_chunks = [chunks[int(i)] for i in idx]

    residual = query_emb.copy()
    trace = []

    for step, i in enumerate(idx, start=1):
        before = safe_norm(residual)
        projection = vector_projection(residual, embs[int(i)])
        residual = residual - float(lambda_value) * projection
        after = safe_norm(residual)
        trace.append({
            "step": step,
            "chunk_id": int(i),
            "dense_similarity": float(sims[int(i)]),
            "residual_norm_before": before,
            "residual_norm_after": after,
        })

    red = redundancy_stats(selected_embs)

    return {
        "method": "Baseline dense top-k sin OA",
        "selected_chunks": selected_chunks,
        "selected_ids": [int(i) for i in idx],
        "sim_q_ctx_mean": float(np.mean([cosine_similarity(query_emb, e) for e in selected_embs])) if len(selected_embs) else 0.0,
        "ild_cosine": ild_cosine(selected_embs) if len(selected_embs) else 0.0,
        "mean_redundancy_cosine": red["mean_redundancy_cosine"],
        "max_redundancy_cosine": red["max_redundancy_cosine"],
        "redundancy_pairwise_count": red["redundancy_pairwise_count"],
        "redundancy_all_pairwise_zero": red["redundancy_all_pairwise_zero"],
        "residual_norm_initial": 1.0,
        "residual_norm_final": float(safe_norm(residual)),
        "top_k": int(k),
        "trace": trace,
    }


def _run_retrieval_once(
    query: str,
    chunks: Sequence[str],
    embs: np.ndarray,
    embed_fn,
    config: OARetrievalConfig,
    custom_queries: Optional[Dict[str, str]],
    include_sparse: bool,
    include_hyde: bool,
) -> Tuple[List[str], np.ndarray, Dict[str, Any], List[Dict[str, Any]]]:
    subqueries = generate_multi_queries(query, custom_queries=custom_queries)
    hyde_queries = generate_hyde_queries(query) if include_hyde else {}

    subquery_texts = list(subqueries.values())
    subquery_aspects = list(subqueries.keys())
    query_emb_matrix = np.asarray(embed_fn(subquery_texts), dtype=np.float32)

    if query_emb_matrix.ndim != 2:
        raise ValueError("embed_fn debe devolver una matriz 2D.")

    query_embs_by_aspect = {aspect: query_emb_matrix[i] for i, aspect in enumerate(subquery_aspects)}
    query_emb_main = np.asarray(embed_fn([query])[0], dtype=np.float32)

    if hyde_queries:
        hyde_texts = list(hyde_queries.values())
        hyde_aspects = list(hyde_queries.keys())
        hyde_matrix = np.asarray(embed_fn(hyde_texts), dtype=np.float32)
        hyde_embs_by_aspect = {aspect: hyde_matrix[i] for i, aspect in enumerate(hyde_aspects)}
    else:
        hyde_embs_by_aspect = {}

    fused_candidates, fusion_info = prepare_fused_candidates(
        query=query,
        query_emb_main=query_emb_main,
        query_embs_by_aspect=query_embs_by_aspect,
        hyde_embs_by_aspect=hyde_embs_by_aspect,
        chunks=chunks,
        embs=embs,
        config=config,
        include_sparse=include_sparse,
        include_hyde=include_hyde,
    )

    if config.rerank_top_n:
        fused_candidates = fused_candidates[: max(1, min(config.rerank_top_n, len(fused_candidates)))]

    selected_chunks, selected_embs, metrics = adaptive_orthogonal_selection(
        query_emb=query_emb_main,
        candidates=fused_candidates,
        config=config,
        total_aspects=len(subqueries),
    )

    baseline_k = max(config.top_k_min, metrics.get("top_k_final_adaptive", config.top_k_min))
    baseline = compute_baseline_dense_metrics(
        query_emb=query_emb_main,
        chunks=chunks,
        embs=embs,
        k=baseline_k,
        lambda_value=config.lambda_relevance,
    )

    metrics["baseline"] = baseline
    metrics["multi_queries"] = subqueries
    metrics["hyde_queries"] = hyde_queries
    metrics["fusion"] = fusion_info
    metrics["source_counts"] = fusion_info.get("source_counts", {})
    metrics["source_retrieval_audit"] = fusion_info.get("source_retrieval_audit", {})
    metrics["unique_by_source_after_rrf"] = fusion_info.get("unique_by_source_after_rrf", {})
    metrics["unique_candidates_before_dedup"] = fusion_info.get("unique_candidates_before_dedup", 0)
    metrics["unique_candidates_after_dedup"] = fusion_info.get("unique_candidates_after_dedup", 0)
    metrics["candidates_before_dedup"] = fusion_info.get("candidates_before_dedup", 0)
    metrics["unique_after_exact_dedup"] = fusion_info.get("unique_after_exact_dedup", 0)
    metrics["unique_after_semantic_dedup"] = fusion_info.get("unique_after_semantic_dedup", 0)
    metrics["exact_duplicate_removed_by_id"] = fusion_info.get("exact_duplicate_removed_by_id", 0)
    metrics["exact_duplicate_removed_by_text_hash"] = fusion_info.get("exact_duplicate_removed_by_text_hash", 0)
    metrics["semantic_duplicate_removed_by_cosine"] = fusion_info.get("semantic_duplicate_removed_by_cosine", 0)
    metrics["semantic_dedup_threshold"] = fusion_info.get("semantic_dedup_threshold", SEMANTIC_DEDUP_THRESHOLD)
    metrics["pool_fused"] = len(fused_candidates)
    metrics["pool_fused_used"] = len(fused_candidates)
    metrics["pool_fused_before_cap"] = fusion_info.get("pool_fused_before_cap", 0)
    metrics["pool_fused_after_cap"] = fusion_info.get("pool_fused_after_cap", len(fused_candidates))
    metrics["alert_residual_triggered"] = bool(metrics.get("residual_norm_final", 0.0) > config.alert_residual)
    metrics.setdefault("warnings", []).extend(fusion_info.get("warnings", []))

    return selected_chunks, selected_embs, metrics, fused_candidates


def make_expanded_config(config: OARetrievalConfig) -> OARetrievalConfig:
    return replace(
        config,
        pool_dense=max(config.pool_dense, config.expanded_pool_dense),
        pool_sparse=max(config.pool_sparse, config.expanded_pool_sparse),
        pool_hyde=max(config.pool_hyde, config.expanded_pool_hyde),
        pool_total_fused=max(config.pool_total_fused, config.expanded_pool_total_fused),
        rerank_top_n=max(config.rerank_top_n, config.expanded_rerank_top_n),
    )


def adaptive_oa_retrieval(
    query: str,
    chunks: Sequence[str],
    embs: np.ndarray,
    embed_fn,
    config: OARetrievalConfig = DEFAULT_OA_CONFIG,
    custom_queries: Optional[Dict[str, str]] = None,
    include_sparse: bool = True,
    include_hyde: bool = True,
) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
    if chunks is None or len(chunks) == 0:
        raise ValueError("chunks no puede estar vacío.")

    embs = as_float32_matrix(embs)

    selected_chunks, selected_embs, metrics, _ = _run_retrieval_once(
        query=query,
        chunks=chunks,
        embs=embs,
        embed_fn=embed_fn,
        config=config,
        custom_queries=custom_queries,
        include_sparse=include_sparse,
        include_hyde=include_hyde,
    )
    metrics["retrieval_expanded"] = False

    if config.enable_expanded_retrieval and metrics.get("residual_norm_final", 0.0) > config.alert_residual:
        first_pass_metrics = dict(metrics)
        expanded_config = make_expanded_config(config)

        exp_chunks, exp_embs, exp_metrics, _ = _run_retrieval_once(
            query=query,
            chunks=chunks,
            embs=embs,
            embed_fn=embed_fn,
            config=expanded_config,
            custom_queries=custom_queries,
            include_sparse=True,
            include_hyde=True,
        )

        exp_metrics["retrieval_expanded"] = True
        exp_metrics["first_pass"] = {
            "residual_norm_final": first_pass_metrics.get("residual_norm_final", 0.0),
            "pool_fused": first_pass_metrics.get("pool_fused", 0),
            "top_k_final_adaptive": first_pass_metrics.get("top_k_final_adaptive", 0),
            "source_counts": first_pass_metrics.get("source_counts", {}),
            "unique_candidates_before_dedup": first_pass_metrics.get("unique_candidates_before_dedup", 0),
            "unique_candidates_after_dedup": first_pass_metrics.get("unique_candidates_after_dedup", 0),
        }

        if exp_metrics.get("residual_norm_final", 999.0) <= first_pass_metrics.get("residual_norm_final", 999.0):
            selected_chunks, selected_embs, metrics = exp_chunks, exp_embs, exp_metrics
        else:
            metrics["retrieval_expanded"] = True
            metrics["expanded_attempt_discarded"] = True
            metrics["expanded_attempt_residual"] = exp_metrics.get("residual_norm_final", 0.0)

        if metrics.get("residual_norm_final", 0.0) > config.alert_residual:
            metrics.setdefault("warnings", []).append({
                "type": "insufficient_coverage_after_expansion",
                "message": (
                    f"Incluso tras recuperación expandida, residual_final={metrics.get('residual_norm_final', 0.0):.4f} "
                    f"> alert_residual={config.alert_residual:.4f}. La cobertura semántica sigue siendo insuficiente."
                ),
            })

    # Diagnóstico no productivo: comparar min_delta_residual=0.003 sin cambiar selección final.
    try:
        diagnostic_base_config = make_expanded_config(config) if metrics.get("retrieval_expanded") else config
        diagnostic_config = replace(
            diagnostic_base_config,
            min_delta_residual=0.003,
            enable_expanded_retrieval=False,
        )

        _, _, diag_metrics, _ = _run_retrieval_once(
            query=query,
            chunks=chunks,
            embs=embs,
            embed_fn=embed_fn,
            config=diagnostic_config,
            custom_queries=custom_queries,
            include_sparse=True,
            include_hyde=True,
        )

        metrics["diagnostic_min_delta_003"] = {
            "min_delta_residual": 0.003,
            "residual_final": float(diag_metrics.get("residual_norm_final", 0.0)),
            "top_k_final": int(diag_metrics.get("top_k_final_adaptive", 0)),
            "redundancy_media": float(diag_metrics.get("mean_redundancy_cosine", 0.0)),
            "similitud_media": float(diag_metrics.get("sim_q_ctx_mean", 0.0)),
        }
    except Exception as diagnostic_error:
        metrics["diagnostic_min_delta_003"] = {
            "error": str(diagnostic_error)
        }

    fused_pool_target = int(config.expanded_pool_total_fused if metrics.get("retrieval_expanded") else config.pool_total_fused)
    pool_fused_used = int(metrics.get("pool_fused_used", metrics.get("pool_fused", 0)))
    metrics["retrieval_ceiling"] = int(min(len(chunks), metrics.get("unique_after_semantic_dedup", len(chunks))))
    metrics["fused_pool_target"] = fused_pool_target
    metrics["fused_pool_achieved_ratio"] = float(pool_fused_used / max(1, fused_pool_target))

    if len(chunks) < fused_pool_target:
        metrics.setdefault("warnings", []).append({
            "type": "index_capacity_warning",
            "message": (
                f"El índice tiene {len(chunks)} chunks recuperables, menor que el objetivo de pool fusionado "
                f"{fused_pool_target}. El límite principal está en corpus/index."
            ),
        })

    metrics["diagnostic_summary"] = {
        "candidates_before_dedup": int(metrics.get("candidates_before_dedup", 0)),
        "unique_after_exact_dedup": int(metrics.get("unique_after_exact_dedup", 0)),
        "unique_after_semantic_dedup": int(metrics.get("unique_after_semantic_dedup", 0)),
        "pool_fused_used": pool_fused_used,
        "selected_count": int(metrics.get("selected_count", metrics.get("top_k_final_adaptive", 0))),
        "residual_final": float(metrics.get("residual_norm_final", 0.0)),
        "alert_residual_triggered": bool(metrics.get("residual_norm_final", 0.0) > config.alert_residual),
        "retrieval_ceiling": int(metrics.get("retrieval_ceiling", 0)),
        "fused_pool_target": fused_pool_target,
        "fused_pool_achieved_ratio": float(metrics.get("fused_pool_achieved_ratio", 0.0)),
    }

    return selected_chunks, selected_embs, metrics


# ------------------------------------------------------------
# Compatibilidad con la firma anterior.
# ------------------------------------------------------------

def orthogonal_attention(
    query_emb,
    chunks,
    embs,
    pool_k=12,
    top_k=3,
    lambda_value=0.95,
    redundancy_penalty=0.10,
    residual_stop=0.05,
    return_trace=True,
):
    config = OARetrievalConfig(
        pool_dense=pool_k,
        pool_sparse=0,
        pool_hyde=0,
        pool_total_fused=pool_k,
        rerank_top_n=pool_k,
        top_k_min=1,
        top_k_max=top_k,
        lambda_relevance=lambda_value,
        redundancy_penalty=redundancy_penalty,
        min_delta_residual=0.008,
        target_residual=residual_stop if residual_stop is not None and residual_stop > 0.1 else 0.60,
        alert_residual=0.70,
        max_redundancy_cosine=0.88,
        reject_non_positive_score=True,
        enable_expanded_retrieval=False,
    )

    embs = as_float32_matrix(embs)
    query_emb = as_float32_vector(query_emb)

    initial_ranking = dense_rank_chunks(
        query_emb=query_emb,
        chunks=chunks,
        embs=embs,
        pool_k=pool_k,
        aspect="legacy",
        source_group="dense_original",
    )

    scores = [c.get("score", 0.0) for c in initial_ranking]
    rels = minmax_normalize(scores)
    for c, r in zip(initial_ranking, rels):
        c["relevance"] = r
        c["aspect_scores"] = {"legacy": r}

    selected_chunks, selected_embs, metrics = adaptive_orthogonal_selection(
        query_emb=query_emb,
        candidates=initial_ranking,
        config=config,
        total_aspects=1,
    )

    if not return_trace:
        metrics.pop("trace", None)

    return selected_chunks, selected_embs, metrics


# ============================================================
# Auditoría exhaustiva de cobertura del documento
# ============================================================

def compute_residual_for_selected_indices(
    query_emb: np.ndarray,
    embs: np.ndarray,
    indices: Sequence[int],
    lambda_value: float = 0.85,
) -> Dict[str, Any]:
    """
    Calcula residual, diversidad y redundancia para una lista explícita de índices.
    Se usa para auditoría exhaustiva: top10, top20, top40 y todos los chunks.
    """
    embs = as_float32_matrix(embs)
    query_emb = normalize_vector(query_emb)

    clean_indices = []
    for i in indices:
        try:
            ii = int(i)
            if 0 <= ii < len(embs) and ii not in clean_indices:
                clean_indices.append(ii)
        except Exception:
            continue

    if not clean_indices:
        return {
            "selected_count": 0,
            "residual_final": safe_norm(query_emb),
            "ild_cosine": 0.0,
            "redundancy_mean": 0.0,
            "mean_similarity": 0.0,
        }

    residual = query_emb.copy()
    selected_embs = embs[clean_indices]

    for ii in clean_indices:
        projection = vector_projection(residual, embs[ii])
        residual = residual - float(lambda_value) * projection

    red = redundancy_stats(selected_embs)

    return {
        "selected_count": int(len(clean_indices)),
        "residual_final": float(safe_norm(residual)),
        "ild_cosine": float(ild_cosine(selected_embs)),
        "redundancy_mean": float(red.get("mean_redundancy_cosine", 0.0)),
        "redundancy_max": float(red.get("max_redundancy_cosine", 0.0)),
        "mean_similarity": float(np.mean([cosine_similarity(query_emb, embs[ii]) for ii in clean_indices])) if clean_indices else 0.0,
        "indices": clean_indices,
    }


def compute_exhaustive_residual_sweep(
    query_emb: np.ndarray,
    chunks: Sequence[str],
    embs: np.ndarray,
    ks: Sequence[Any] = (10, 20, 40, "all"),
    lambda_value: float = 0.85,
    alert_residual: float = 0.70,
) -> Dict[str, Any]:
    """
    Evalúa cuánto podría bajar el residual usando recuperación exhaustiva.

    Si usar todos los chunks no baja de alert_residual, el límite ya no se
    atribuye al selector, sino a cobertura semántica insuficiente del documento
    frente a la consulta.
    """
    embs = as_float32_matrix(embs)
    query_emb = normalize_vector(query_emb)

    sims = np.array([cosine_similarity(query_emb, e) for e in embs], dtype=np.float32)
    ranked_idx = list(np.argsort(-sims))

    rows = []
    for k in ks:
        if k == "all":
            label = "all_chunks"
            selected_idx = ranked_idx
        else:
            kk = max(1, min(int(k), len(ranked_idx)))
            label = f"top_{kk}"
            selected_idx = ranked_idx[:kk]

        m = compute_residual_for_selected_indices(
            query_emb=query_emb,
            embs=embs,
            indices=selected_idx,
            lambda_value=lambda_value,
        )
        m["configuration"] = label
        rows.append(m)

    all_row = next((r for r in rows if r.get("configuration") == "all_chunks"), rows[-1] if rows else {})
    insufficient = bool(float(all_row.get("residual_final", 1.0)) > float(alert_residual))

    return {
        "rows": rows,
        "document_semantic_coverage_insufficient": insufficient,
        "alert_residual": float(alert_residual),
        "all_chunks_residual_final": float(all_row.get("residual_final", 0.0)),
        "total_chunks_available": int(len(chunks)),
    }

# ============================================================
# Evaluación de ablación del pipeline OA/RAG
# ============================================================

def _sum_new_unique_candidates(audit: Dict[str, Dict[str, int]]) -> int:
    total = 0
    for group, data in (audit or {}).items():
        if group == "dense_original":
            continue
        total += int(data.get("new_unique_candidates_added", 0))
    return total


def _simple_union_candidates(
    rankings: Sequence[Sequence[Dict[str, Any]]],
    embs: np.ndarray,
    chunks: Sequence[str],
    config: OARetrievalConfig,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Unión simple sin RRF, útil para ablaciones donde se quiere medir el aporte
    de añadir fuentes sin activar todavía la fusión RRF.
    """
    candidates_before = sum(len(r) for r in rankings)
    seen_ids = set()
    merged: List[Dict[str, Any]] = []

    for ranking in rankings:
        for item in ranking:
            cid = int(item.get("chunk_id", item.get("document_id", -1)))
            if cid < 0 or cid in seen_ids:
                continue
            seen_ids.add(cid)
            cand = dict(item)
            cand["document_id"] = cid
            cand["chunk_id"] = cid
            cand["rrf_score"] = float(item.get("score", 0.0))
            cand["source_groups"] = {item.get("source_group", "unknown"): 1}
            aspect = item.get("aspect")
            cand["aspect_rrf"] = {}
            if aspect in VALID_ASPECTS:
                cand["aspect_rrf"][aspect] = max(0.0, float(item.get("score", 0.0)))
            merged.append(cand)

    merged = attach_candidate_embeddings(merged, embs=embs, chunks=chunks)
    normalize_aspect_scores(merged)

    scores = [float(c.get("score", c.get("rrf_score", 0.0))) for c in merged]
    rels = minmax_normalize(scores)
    for cand, rel in zip(merged, rels):
        cand["relevance"] = float(rel)

    merged = merged[: max(1, min(int(config.pool_total_fused), len(merged)))]
    audit = source_retrieval_audit(rankings)

    duplicates_removed_by_id = int(candidates_before - len(seen_ids))
    return merged, {
        "candidates_before_dedup": int(candidates_before),
        "unique_after_exact_dedup": int(len(seen_ids)),
        "unique_after_semantic_dedup": int(len(seen_ids)),
        "unique_candidates": int(len(seen_ids)),
        "pool_fused_used": int(len(merged)),
        "duplicates_removed_by_id": duplicates_removed_by_id,
        "duplicates_removed_by_text_hash": 0,
        "semantic_duplicates_removed": 0,
        "exact_duplicate_removed_by_id": duplicates_removed_by_id,
        "exact_duplicate_removed_by_text_hash": 0,
        "semantic_duplicate_removed_by_cosine": 0,
        "semantic_dedup_threshold": float(SEMANTIC_DEDUP_THRESHOLD),
        "source_retrieval_audit": audit,
        "new_unique_candidates_added": int(_sum_new_unique_candidates(audit)),
    }


def _rrf_candidates_for_ablation(
    rankings: Sequence[Sequence[Dict[str, Any]]],
    embs: np.ndarray,
    chunks: Sequence[str],
    config: OARetrievalConfig,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    candidates_before = sum(len(r) for r in rankings)
    fused = reciprocal_rank_fusion(rankings, k=config.rrf_k)
    fused = attach_candidate_embeddings(fused, embs=embs, chunks=chunks)
    fused_text, _removed_text = deduplicate_by_text_hash(fused)
    fused_sem, _removed_sem = semantic_deduplicate_after_rrf(
        fused_text,
        threshold=SEMANTIC_DEDUP_THRESHOLD,
    )
    normalize_aspect_scores(fused_sem)

    rrf_values = [float(c.get("rrf_score", 0.0)) for c in fused_sem]
    rels = minmax_normalize(rrf_values)
    for cand, rel in zip(fused_sem, rels):
        cand["relevance"] = float(rel)

    fused_used = fused_sem[: max(1, min(int(config.pool_total_fused), len(fused_sem)))]
    audit = source_retrieval_audit(rankings)

    duplicates_removed_by_id = int(candidates_before - len(fused))
    return fused_used, {
        "candidates_before_dedup": int(candidates_before),
        "unique_after_exact_dedup": int(len(fused_text)),
        "unique_after_semantic_dedup": int(len(fused_sem)),
        "unique_candidates": int(len(fused_sem)),
        "pool_fused_used": int(len(fused_used)),
        "duplicates_removed_by_id": duplicates_removed_by_id,
        "duplicates_removed_by_text_hash": int(_removed_text),
        "semantic_duplicates_removed": int(_removed_sem),
        "exact_duplicate_removed_by_id": duplicates_removed_by_id,
        "exact_duplicate_removed_by_text_hash": int(_removed_text),
        "semantic_duplicate_removed_by_cosine": int(_removed_sem),
        "semantic_dedup_threshold": float(SEMANTIC_DEDUP_THRESHOLD),
        "source_retrieval_audit": audit,
        "new_unique_candidates_added": int(_sum_new_unique_candidates(audit)),
    }


def _ablation_config(
    base_config: OARetrievalConfig,
    without_aspect_coverage: bool = False,
    without_residual_gain: bool = False,
    without_redundancy_penalty: bool = False,
) -> OARetrievalConfig:
    cfg = replace(base_config, enable_expanded_retrieval=False)

    if without_aspect_coverage:
        cfg = replace(
            cfg,
            score_w_aspect_coverage=0.0,
            aspect_threshold=1.01,
            evidence_required_for_aspect=False,
        )

    if without_residual_gain:
        cfg = replace(
            cfg,
            score_w_delta_residual=0.0,
            min_delta_residual=0.0,
        )

    if without_redundancy_penalty:
        cfg = replace(
            cfg,
            score_w_redundancy=0.0,
            redundancy_penalty=0.0,
            max_redundancy_cosine=1.01,
        )

    return cfg


def _ablation_row_from_selection(
    scenario: str,
    selected_chunks: List[str],
    selected_embs: np.ndarray,
    metrics: Dict[str, Any],
    candidate_info: Dict[str, Any],
    latency_ms: float,
) -> Dict[str, Any]:
    return {
        "scenario": scenario,
        "total_candidates": int(candidate_info.get("candidates_before_dedup", 0)),
        "unique_candidates": int(candidate_info.get("unique_candidates", 0)),
        "pool_fused_used": int(candidate_info.get("pool_fused_used", 0)),
        "selected_count": int(metrics.get("top_k_final_adaptive", len(selected_chunks))),
        "mean_similarity": float(metrics.get("sim_q_ctx_mean", 0.0)),
        "ild_cosine": float(metrics.get("ild_cosine", 0.0)),
        "redundancy_mean": float(metrics.get("mean_redundancy_cosine", 0.0)),
        "redundancy_max": float(metrics.get("max_redundancy_cosine", 0.0)),
        "residual_final": float(metrics.get("residual_norm_final", 0.0)),
        "alert_residual_triggered": bool(metrics.get("residual_norm_final", 0.0) > 0.70),
        "new_unique_candidates_added": int(candidate_info.get("new_unique_candidates_added", 0)),
        "rejected_non_positive_score": int(metrics.get("rejected_by_non_positive_score", 0)),
        "rejected_redundancy": int(metrics.get("rejected_by_redundancy", 0)),
        "rejected_low_residual_gain": int(metrics.get("rejected_by_low_delta", 0)),
        "latency_ms": float(latency_ms),
        "candidates_before_dedup": int(candidate_info.get("candidates_before_dedup", 0)),
        "unique_after_exact_dedup": int(candidate_info.get("unique_after_exact_dedup", candidate_info.get("unique_candidates", 0))),
        "unique_after_semantic_dedup": int(candidate_info.get("unique_after_semantic_dedup", candidate_info.get("unique_candidates", 0))),
        "duplicates_removed_by_id": int(candidate_info.get("duplicates_removed_by_id", candidate_info.get("exact_duplicate_removed_by_id", 0))),
        "duplicates_removed_by_text_hash": int(candidate_info.get("duplicates_removed_by_text_hash", candidate_info.get("exact_duplicate_removed_by_text_hash", 0))),
        "semantic_duplicates_removed": int(candidate_info.get("semantic_duplicates_removed", candidate_info.get("semantic_duplicate_removed_by_cosine", 0))),
    }


def evaluate_ablation_study(
    query: str,
    chunks: Sequence[str],
    embs: np.ndarray,
    embed_fn,
    config: OARetrievalConfig = DEFAULT_OA_CONFIG,
) -> Dict[str, Any]:
    """
    Evalúa nueve variantes del pipeline OA/RAG usando el mismo corpus y consulta.

    Escenarios:
    1. Dense top-k baseline
    2. Dense + OA adaptativo
    3. Dense + sparse + OA
    4. Dense + subqueries + OA
    5. Dense + sparse + subqueries + RRF + OA
    6. Dense + sparse + subqueries + HyDE + RRF + OA
    7. Pipeline completo sin aspect_coverage
    8. Pipeline completo sin residual_gain
    9. Pipeline completo sin redundancy_penalty
    """
    import time

    if chunks is None or len(chunks) == 0:
        return {"rows": [], "summary": ["No hay chunks para evaluar ablación."]}

    chunks = list(chunks)
    embs = as_float32_matrix(embs)
    query_emb_main = np.asarray(embed_fn([query])[0], dtype=np.float32)

    subqueries = generate_multi_queries(query)
    subquery_texts = list(subqueries.values())
    subquery_aspects = list(subqueries.keys())
    subquery_embs = np.asarray(embed_fn(subquery_texts), dtype=np.float32)
    hyde_queries = generate_hyde_queries(query)
    hyde_texts = list(hyde_queries.values())
    hyde_aspects = list(hyde_queries.keys())
    hyde_embs = np.asarray(embed_fn(hyde_texts), dtype=np.float32)

    def build_rankings(use_sparse: bool, use_subqueries: bool, use_hyde: bool) -> List[List[Dict[str, Any]]]:
        rankings: List[List[Dict[str, Any]]] = []
        rankings.append(dense_rank_chunks(
            query_emb=query_emb_main,
            chunks=chunks,
            embs=embs,
            pool_k=config.pool_dense,
            aspect="original",
            source_group="dense_original",
        ))

        if use_subqueries:
            for aspect, emb in zip(subquery_aspects, subquery_embs):
                rankings.append(dense_rank_chunks(
                    query_emb=emb,
                    chunks=chunks,
                    embs=embs,
                    pool_k=config.pool_dense,
                    aspect=aspect,
                    source_group="dense_subqueries",
                ))

        if use_sparse:
            rankings.append(sparse_rank_chunks(
                query=query,
                chunks=chunks,
                pool_k=config.pool_sparse,
                aspect="original",
                source_group="sparse_original",
            ))
            if use_subqueries:
                for aspect, subquery in subqueries.items():
                    rankings.append(sparse_rank_chunks(
                        query=subquery,
                        chunks=chunks,
                        pool_k=config.pool_sparse,
                        aspect=aspect,
                        source_group="sparse_subqueries",
                    ))

        if use_hyde:
            for aspect, emb in zip(hyde_aspects, hyde_embs):
                clean_aspect = aspect.replace("hyde_", "")
                rankings.append(dense_rank_chunks(
                    query_emb=emb,
                    chunks=chunks,
                    embs=embs,
                    pool_k=config.pool_hyde,
                    aspect=clean_aspect,
                    source_group="hyde",
                ))

        return rankings

    rows: List[Dict[str, Any]] = []

    # 1. Dense top-k baseline
    t0 = time.perf_counter()
    baseline = compute_baseline_dense_metrics(
        query_emb=query_emb_main,
        chunks=chunks,
        embs=embs,
        k=min(config.top_k_max, len(chunks)),
        lambda_value=config.lambda_relevance,
    )
    latency = (time.perf_counter() - t0) * 1000.0
    dense_candidates = dense_rank_chunks(query_emb_main, chunks, embs, config.pool_dense, aspect="original", source_group="dense_original")
    rows.append({
        "scenario": "1. Dense top-k baseline",
        "total_candidates": int(len(dense_candidates)),
        "unique_candidates": int(len({c.get("chunk_id") for c in dense_candidates})),
        "pool_fused_used": int(len(dense_candidates)),
        "selected_count": int(baseline.get("top_k", 0)),
        "mean_similarity": float(baseline.get("sim_q_ctx_mean", 0.0)),
        "ild_cosine": float(baseline.get("ild_cosine", 0.0)),
        "redundancy_mean": float(baseline.get("mean_redundancy_cosine", 0.0)),
        "redundancy_max": float(baseline.get("max_redundancy_cosine", 0.0)),
        "residual_final": float(baseline.get("residual_norm_final", 0.0)),
        "alert_residual_triggered": bool(baseline.get("residual_norm_final", 0.0) > config.alert_residual),
        "new_unique_candidates_added": 0,
        "rejected_non_positive_score": 0,
        "rejected_redundancy": 0,
        "rejected_low_residual_gain": 0,
        "latency_ms": float(latency),
    })

    variant_specs = [
        ("2. Dense + OA adaptativo", False, False, False, False, False, False, False),
        ("3. Dense + sparse + OA", True, False, False, False, False, False, False),
        ("4. Dense + subqueries + OA", False, True, False, False, False, False, False),
        ("5. Dense + sparse + subqueries + RRF + OA", True, True, False, True, False, False, False),
        ("6. Dense + sparse + subqueries + HyDE + RRF + OA", True, True, True, True, False, False, False),
        ("7. Pipeline completo sin aspect_coverage", True, True, True, True, True, False, False),
        ("8. Pipeline completo sin residual_gain", True, True, True, True, False, True, False),
        ("9. Pipeline completo sin redundancy_penalty", True, True, True, True, False, False, True),
    ]

    for (
        scenario,
        use_sparse,
        use_subqueries,
        use_hyde,
        use_rrf,
        without_aspect,
        without_residual,
        without_redundancy,
    ) in variant_specs:
        t0 = time.perf_counter()
        rankings = build_rankings(use_sparse=use_sparse, use_subqueries=use_subqueries, use_hyde=use_hyde)
        cfg = _ablation_config(
            config,
            without_aspect_coverage=without_aspect,
            without_residual_gain=without_residual,
            without_redundancy_penalty=without_redundancy,
        )

        if use_rrf:
            candidates, candidate_info = _rrf_candidates_for_ablation(rankings, embs=embs, chunks=chunks, config=cfg)
        else:
            candidates, candidate_info = _simple_union_candidates(rankings, embs=embs, chunks=chunks, config=cfg)

        if cfg.rerank_top_n:
            candidates = candidates[: max(1, min(cfg.rerank_top_n, len(candidates)))]
            candidate_info["pool_fused_used"] = int(len(candidates))

        selected_chunks, selected_embs, metrics = adaptive_orthogonal_selection(
            query_emb=query_emb_main,
            candidates=candidates,
            config=cfg,
            total_aspects=len(VALID_ASPECTS),
        )
        latency = (time.perf_counter() - t0) * 1000.0
        rows.append(_ablation_row_from_selection(scenario, selected_chunks, selected_embs, metrics, candidate_info, latency))

    summary = []
    if rows:
        best_residual = min(rows, key=lambda x: x.get("residual_final", 999.0))
        best_diversity = max(rows, key=lambda x: x.get("ild_cosine", 0.0))
        best_redundancy = min(rows, key=lambda x: x.get("redundancy_mean", 999.0))
        best_unique = max(rows, key=lambda x: x.get("new_unique_candidates_added", 0))

        summary = [
            f"Mejor reducción de residual: {best_residual['scenario']} (residual_final={best_residual['residual_final']:.4f}).",
            f"Mayor diversidad: {best_diversity['scenario']} (ILD={best_diversity['ild_cosine']:.4f}).",
            f"Menor redundancia media: {best_redundancy['scenario']} (redundancy_mean={best_redundancy['redundancy_mean']:.4f}).",
            f"Mayor aporte de candidatos únicos nuevos: {best_unique['scenario']} (new_unique_candidates_added={best_unique['new_unique_candidates_added']}).",
        ]

    return {"rows": rows, "summary": summary}



# ============================================================
# Política automática de modos OA/RAG
# ============================================================

def make_residual_priority_config(config: OARetrievalConfig) -> OARetrievalConfig:
    """
    Fórmula orientada a reducir residual:

    score_OA =
      0.45 * relevance
    + 0.35 * delta_residual
    + 0.10 * aspect_coverage
    - 0.10 * redundancy
    """
    return replace(
        config,
        enable_expanded_retrieval=False,
        score_w_relevance=0.45,
        score_w_delta_residual=0.35,
        score_w_aspect_coverage=0.10,
        score_w_redundancy=0.10,
    )


def make_current_formula_config(config: OARetrievalConfig) -> OARetrievalConfig:
    """
    Fórmula anterior para comparación diagnóstica:

    score_OA =
      0.55 * relevance
    + 0.20 * delta_residual
    + 0.15 * aspect_coverage
    - 0.10 * redundancy
    """
    return replace(
        config,
        enable_expanded_retrieval=False,
        score_w_relevance=0.55,
        score_w_delta_residual=0.20,
        score_w_aspect_coverage=0.15,
        score_w_redundancy=0.10,
    )


def _build_rankings_for_mode(
    query: str,
    chunks: Sequence[str],
    embs: np.ndarray,
    embed_fn,
    config: OARetrievalConfig,
    use_sparse: bool,
    use_subqueries: bool,
    use_hyde: bool,
) -> List[List[Dict[str, Any]]]:
    chunks = list(chunks)
    embs = as_float32_matrix(embs)
    query_emb_main = np.asarray(embed_fn([query])[0], dtype=np.float32)

    rankings: List[List[Dict[str, Any]]] = []

    rankings.append(dense_rank_chunks(
        query_emb=query_emb_main,
        chunks=chunks,
        embs=embs,
        pool_k=config.pool_dense,
        aspect="original",
        source_group="dense_original",
    ))

    if use_subqueries:
        subqueries = generate_multi_queries(query)
        subquery_texts = list(subqueries.values())
        subquery_aspects = list(subqueries.keys())
        subquery_embs = np.asarray(embed_fn(subquery_texts), dtype=np.float32)

        for aspect, emb in zip(subquery_aspects, subquery_embs):
            rankings.append(dense_rank_chunks(
                query_emb=emb,
                chunks=chunks,
                embs=embs,
                pool_k=config.pool_dense,
                aspect=aspect,
                source_group="dense_subqueries",
            ))

    if use_sparse:
        rankings.append(sparse_rank_chunks(
            query=query,
            chunks=chunks,
            pool_k=config.pool_sparse,
            aspect="original",
            source_group="sparse_original",
        ))

        if use_subqueries:
            subqueries = generate_multi_queries(query)
            for aspect, subquery in subqueries.items():
                rankings.append(sparse_rank_chunks(
                    query=subquery,
                    chunks=chunks,
                    pool_k=config.pool_sparse,
                    aspect=aspect,
                    source_group="sparse_subqueries",
                ))

    if use_hyde:
        hyde_queries = generate_hyde_queries(query)
        hyde_texts = list(hyde_queries.values())
        hyde_aspects = list(hyde_queries.keys())
        hyde_embs = np.asarray(embed_fn(hyde_texts), dtype=np.float32)

        for aspect, emb in zip(hyde_aspects, hyde_embs):
            clean_aspect = aspect.replace("hyde_", "")
            rankings.append(dense_rank_chunks(
                query_emb=emb,
                chunks=chunks,
                embs=embs,
                pool_k=config.pool_hyde,
                aspect=clean_aspect,
                source_group="hyde",
            ))

    return rankings


def _row_from_mode_metrics(mode_name: str, metrics: Dict[str, Any], candidate_info: Dict[str, Any], latency_ms: float) -> Dict[str, Any]:
    return {
        "mode": mode_name,
        "total_candidates": int(candidate_info.get("candidates_before_dedup", 0)),
        "unique_candidates": int(candidate_info.get("unique_candidates", candidate_info.get("unique_after_semantic_dedup", 0))),
        "pool_fused_used": int(candidate_info.get("pool_fused_used", 0)),
        "selected_count": int(metrics.get("selected_count", metrics.get("top_k_final_adaptive", 0))),
        "mean_similarity": float(metrics.get("sim_q_ctx_mean", 0.0)),
        "ild_cosine": float(metrics.get("ild_cosine", 0.0)),
        "redundancy_mean": float(metrics.get("mean_redundancy_cosine", 0.0)),
        "redundancy_max": float(metrics.get("max_redundancy_cosine", 0.0)),
        "residual_final": float(metrics.get("residual_norm_final", 0.0)),
        "alert_residual_triggered": bool(metrics.get("residual_norm_final", 0.0) > 0.70),
        "new_unique_candidates_added": int(candidate_info.get("new_unique_candidates_added", 0)),
        "rejected_non_positive_score": int(metrics.get("rejected_by_non_positive_score", 0)),
        "rejected_redundancy": int(metrics.get("rejected_by_redundancy", 0)),
        "rejected_low_residual_gain": int(metrics.get("rejected_by_low_delta", 0)),
        "latency_ms": float(latency_ms),
        "candidates_before_dedup": int(candidate_info.get("candidates_before_dedup", 0)),
        "unique_after_exact_dedup": int(candidate_info.get("unique_after_exact_dedup", candidate_info.get("unique_candidates", 0))),
        "unique_after_semantic_dedup": int(candidate_info.get("unique_after_semantic_dedup", candidate_info.get("unique_candidates", 0))),
        "duplicates_removed_by_id": int(candidate_info.get("duplicates_removed_by_id", candidate_info.get("exact_duplicate_removed_by_id", 0))),
        "duplicates_removed_by_text_hash": int(candidate_info.get("duplicates_removed_by_text_hash", candidate_info.get("exact_duplicate_removed_by_text_hash", 0))),
        "semantic_duplicates_removed": int(candidate_info.get("semantic_duplicates_removed", candidate_info.get("semantic_duplicate_removed_by_cosine", 0))),
    }


def _run_policy_mode(
    mode_name: str,
    query: str,
    chunks: Sequence[str],
    embs: np.ndarray,
    embed_fn,
    config: OARetrievalConfig,
    use_sparse: bool,
    use_subqueries: bool,
    use_hyde: bool,
    use_rrf: bool,
) -> Tuple[List[str], np.ndarray, Dict[str, Any], Dict[str, Any]]:
    import time

    t0 = time.perf_counter()
    chunks = list(chunks)
    embs = as_float32_matrix(embs)
    query_emb_main = np.asarray(embed_fn([query])[0], dtype=np.float32)

    rankings = _build_rankings_for_mode(
        query=query,
        chunks=chunks,
        embs=embs,
        embed_fn=embed_fn,
        config=config,
        use_sparse=use_sparse,
        use_subqueries=use_subqueries,
        use_hyde=use_hyde,
    )

    if use_rrf:
        candidates, candidate_info = _rrf_candidates_for_ablation(rankings, embs=embs, chunks=chunks, config=config)
    else:
        candidates, candidate_info = _simple_union_candidates(rankings, embs=embs, chunks=chunks, config=config)

    if config.rerank_top_n:
        candidates = candidates[: max(1, min(config.rerank_top_n, len(candidates)))]
        candidate_info["pool_fused_used"] = int(len(candidates))

    selected_chunks, selected_embs, metrics = adaptive_orthogonal_selection(
        query_emb=query_emb_main,
        candidates=candidates,
        config=config,
        total_aspects=len(VALID_ASPECTS),
    )

    latency_ms = (time.perf_counter() - t0) * 1000.0

    baseline_k = max(config.top_k_min, metrics.get("top_k_final_adaptive", config.top_k_min))
    baseline = compute_baseline_dense_metrics(
        query_emb=query_emb_main,
        chunks=chunks,
        embs=embs,
        k=baseline_k,
        lambda_value=config.lambda_relevance,
    )

    metrics["baseline"] = baseline
    metrics["retrieval_mode"] = mode_name
    metrics["policy_latency_ms"] = float(latency_ms)
    metrics["pool_fused"] = int(candidate_info.get("pool_fused_used", 0))
    metrics["pool_fused_used"] = int(candidate_info.get("pool_fused_used", 0))
    metrics["candidates_before_dedup"] = int(candidate_info.get("candidates_before_dedup", 0))
    metrics["unique_after_exact_dedup"] = int(candidate_info.get("unique_after_exact_dedup", candidate_info.get("unique_candidates", 0)))
    metrics["unique_after_semantic_dedup"] = int(candidate_info.get("unique_after_semantic_dedup", candidate_info.get("unique_candidates", 0)))
    metrics["unique_candidates_after_dedup"] = int(candidate_info.get("unique_after_semantic_dedup", candidate_info.get("unique_candidates", 0)))
    metrics["duplicates_removed_by_id"] = int(candidate_info.get("duplicates_removed_by_id", candidate_info.get("exact_duplicate_removed_by_id", 0)))
    metrics["duplicates_removed_by_text_hash"] = int(candidate_info.get("duplicates_removed_by_text_hash", candidate_info.get("exact_duplicate_removed_by_text_hash", 0)))
    metrics["semantic_duplicates_removed"] = int(candidate_info.get("semantic_duplicates_removed", candidate_info.get("semantic_duplicate_removed_by_cosine", 0)))
    metrics["exact_duplicate_removed_by_id"] = metrics["duplicates_removed_by_id"]
    metrics["exact_duplicate_removed_by_text_hash"] = metrics["duplicates_removed_by_text_hash"]
    metrics["semantic_duplicate_removed_by_cosine"] = metrics["semantic_duplicates_removed"]
    metrics["semantic_dedup_threshold"] = float(candidate_info.get("semantic_dedup_threshold", SEMANTIC_DEDUP_THRESHOLD))
    metrics["source_retrieval_audit"] = candidate_info.get("source_retrieval_audit", {})
    metrics["new_unique_candidates_added"] = int(candidate_info.get("new_unique_candidates_added", 0))
    metrics["alert_residual_triggered"] = bool(metrics.get("residual_norm_final", 0.0) > config.alert_residual)

    row = _row_from_mode_metrics(mode_name, metrics, candidate_info, latency_ms)

    return selected_chunks, selected_embs, metrics, row


def _choose_best_policy_result(results: List[Tuple[List[str], np.ndarray, Dict[str, Any], Dict[str, Any]]], config: OARetrievalConfig):
    """
    Elige el menor residual siempre que redundancy_mean <= 0.60.
    Si hay empate práctico, elige mayor ILD.
    """
    if not results:
        raise ValueError("No hay resultados de modos para seleccionar.")

    admissible = [
        item for item in results
        if float(item[2].get("mean_redundancy_cosine", 0.0)) <= 0.60
    ]

    pool = admissible if admissible else results

    def key_fn(item):
        metrics = item[2]
        return (
            float(metrics.get("residual_norm_final", 999.0)),
            -float(metrics.get("ild_cosine", 0.0)),
        )

    return sorted(pool, key=key_fn)[0]


def adaptive_oa_auto_modes(
    query: str,
    chunks: Sequence[str],
    embs: np.ndarray,
    embed_fn,
    config: OARetrievalConfig = DEFAULT_OA_CONFIG,
) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
    """
    Política automática:
    1. coverage_first: dense + sparse + OA, sin HyDE y sin subqueries.
    2. balanced: dense + sparse + subqueries + RRF + OA.
    3. expanded: dense + sparse + subqueries + HyDE + RRF + OA, solo si los dos anteriores fallan.

    La selección productiva usa la fórmula residual-priority:
      0.45 relevance + 0.35 delta_residual + 0.10 aspect_coverage - 0.10 redundancy.
    """
    if chunks is None or len(chunks) == 0:
        raise ValueError("chunks no puede estar vacío.")

    chunks = list(chunks)
    embs = as_float32_matrix(embs)

    prod_cfg = make_residual_priority_config(config)
    current_cfg = make_current_formula_config(config)

    executed: List[Tuple[List[str], np.ndarray, Dict[str, Any], Dict[str, Any]]] = []

    # Diagnóstico de fórmula actual vs fórmula propuesta sobre coverage_first.
    formula_comparison: List[Dict[str, Any]] = []
    try:
        _, _, current_metrics, current_row = _run_policy_mode(
            mode_name="coverage_first / fórmula actual",
            query=query,
            chunks=chunks,
            embs=embs,
            embed_fn=embed_fn,
            config=current_cfg,
            use_sparse=True,
            use_subqueries=False,
            use_hyde=False,
            use_rrf=False,
        )
        current_row["formula"] = "0.55 relevance + 0.20 delta + 0.15 aspect - 0.10 redundancy"
        formula_comparison.append(current_row)
    except Exception as e:
        formula_comparison.append({"mode": "coverage_first / fórmula actual", "error": str(e)})

    coverage = _run_policy_mode(
        mode_name="coverage_first",
        query=query,
        chunks=chunks,
        embs=embs,
        embed_fn=embed_fn,
        config=prod_cfg,
        use_sparse=True,
        use_subqueries=False,
        use_hyde=False,
        use_rrf=False,
    )
    coverage[3]["formula"] = "0.45 relevance + 0.35 delta + 0.10 aspect - 0.10 redundancy"
    formula_comparison.append(dict(coverage[3]))
    executed.append(coverage)

    hyde_executed = False
    hyde_skip_reason = "HyDE no ejecutado: coverage_first ya controló residual." if coverage[2].get("residual_norm_final", 999) <= config.alert_residual else ""

    if coverage[2].get("residual_norm_final", 999.0) > config.alert_residual:
        balanced = _run_policy_mode(
            mode_name="balanced",
            query=query,
            chunks=chunks,
            embs=embs,
            embed_fn=embed_fn,
            config=prod_cfg,
            use_sparse=True,
            use_subqueries=True,
            use_hyde=False,
            use_rrf=True,
        )
        executed.append(balanced)

        if balanced[2].get("residual_norm_final", 999.0) > config.alert_residual:
            expanded = _run_policy_mode(
                mode_name="expanded",
                query=query,
                chunks=chunks,
                embs=embs,
                embed_fn=embed_fn,
                config=prod_cfg,
                use_sparse=True,
                use_subqueries=True,
                use_hyde=True,
                use_rrf=True,
            )
            executed.append(expanded)
            hyde_executed = True
            hyde_new = int(expanded[3].get("new_unique_candidates_added", 0))
            if hyde_new == 0:
                hyde_skip_reason = "HyDE ejecutado solo como fallback, pero no aportó candidatos únicos nuevos."
        else:
            hyde_skip_reason = "HyDE no ejecutado: balanced ya controló o mejoró residual sin necesidad de HyDE."

    chosen = _choose_best_policy_result(executed, config)
    selected_chunks, selected_embs, metrics, chosen_row = chosen

    mode_rows = [item[3] for item in executed]
    metrics["retrieval_mode_policy"] = {
        "chosen_mode": chosen_row.get("mode", ""),
        "hyde_executed": bool(hyde_executed),
        "hyde_skip_reason": hyde_skip_reason,
        "selection_rule": "menor residual_final con redundancy_mean <= 0.60; empate por mayor ILD",
        "productive_formula": "0.45 relevance + 0.35 delta_residual + 0.10 aspect_coverage - 0.10 redundancy",
        "previous_formula": "0.55 relevance + 0.20 delta_residual + 0.15 aspect_coverage - 0.10 redundancy",
    }
    metrics["retrieval_mode_comparison"] = mode_rows
    metrics["scoring_formula_comparison"] = formula_comparison
    metrics["retrieval_expanded"] = bool(chosen_row.get("mode") == "expanded")
    metrics["retrieval_ceiling"] = int(len(chunks))
    metrics["fused_pool_target"] = int(config.pool_total_fused)
    metrics["fused_pool_achieved_ratio"] = float(metrics.get("pool_fused_used", 0) / max(1, config.pool_total_fused))

    if metrics.get("residual_norm_final", 0.0) > config.alert_residual:
        metrics.setdefault("warnings", []).append({
            "type": "auto_modes_residual_still_high",
            "message": (
                f"Ningún modo automático dejó residual_final <= {config.alert_residual:.2f}. "
                f"Modo elegido: {chosen_row.get('mode', '')}, residual_final={metrics.get('residual_norm_final', 0.0):.4f}."
            ),
        })

    return selected_chunks, selected_embs, metrics




# ============================================================
# Política automática de modos OA/RAG calibrada
# (definición final; sobrescribe la versión anterior)
# ============================================================

def make_residual_priority_config(config: OARetrievalConfig) -> OARetrievalConfig:
    """
    Fórmula productiva orientada a reducir residual:

    score_OA =
      0.45 * relevance
    + 0.35 * delta_residual
    + 0.10 * aspect_coverage
    - 0.10 * redundancy
    """
    return replace(
        config,
        enable_expanded_retrieval=False,
        score_w_relevance=0.45,
        score_w_delta_residual=0.35,
        score_w_aspect_coverage=0.10,
        score_w_redundancy=0.10,
        aspect_saturation_cap_per_chunk=0.80,
    )


def make_current_formula_config(config: OARetrievalConfig) -> OARetrievalConfig:
    """
    Fórmula anterior para comparación diagnóstica.
    """
    return replace(
        config,
        enable_expanded_retrieval=False,
        score_w_relevance=0.55,
        score_w_delta_residual=0.20,
        score_w_aspect_coverage=0.15,
        score_w_redundancy=0.10,
        aspect_saturation_cap_per_chunk=0.80,
    )


def _mode_args_for_name(mode_name: str) -> Dict[str, bool]:
    if mode_name.startswith("coverage_first"):
        return {"use_sparse": True, "use_subqueries": False, "use_hyde": False, "use_rrf": False}
    if mode_name.startswith("expanded"):
        return {"use_sparse": True, "use_subqueries": True, "use_hyde": True, "use_rrf": True}
    # balanced y variantes
    return {"use_sparse": True, "use_subqueries": True, "use_hyde": False, "use_rrf": True}


def _candidate_info_to_diagnostic(candidate_info: Dict[str, Any], metrics: Dict[str, Any], config: OARetrievalConfig) -> Dict[str, Any]:
    pool_used = int(candidate_info.get("pool_fused_used", metrics.get("pool_fused_used", metrics.get("pool_fused", 0))))
    return {
        "candidates_before_dedup": int(candidate_info.get("candidates_before_dedup", metrics.get("candidates_before_dedup", 0))),
        "unique_after_exact_dedup": int(candidate_info.get("unique_after_exact_dedup", metrics.get("unique_after_exact_dedup", 0))),
        "unique_after_semantic_dedup": int(candidate_info.get("unique_after_semantic_dedup", metrics.get("unique_after_semantic_dedup", 0))),
        "pool_fused_used": pool_used,
        "duplicates_removed_by_id": int(candidate_info.get("duplicates_removed_by_id", metrics.get("duplicates_removed_by_id", 0))),
        "duplicates_removed_by_text_hash": int(candidate_info.get("duplicates_removed_by_text_hash", metrics.get("duplicates_removed_by_text_hash", 0))),
        "semantic_duplicates_removed": int(candidate_info.get("semantic_duplicates_removed", metrics.get("semantic_duplicates_removed", 0))),
        "selected_count": int(metrics.get("selected_count", metrics.get("top_k_final_adaptive", 0))),
        "residual_final": float(metrics.get("residual_norm_final", 0.0)),
        "alert_residual_triggered": bool(metrics.get("residual_norm_final", 0.0) > config.alert_residual),
        "semantic_dedup_threshold": float(candidate_info.get("semantic_dedup_threshold", SEMANTIC_DEDUP_THRESHOLD)),
    }


def _run_policy_mode_with_info(
    mode_name: str,
    query: str,
    chunks: Sequence[str],
    embs: np.ndarray,
    embed_fn,
    config: OARetrievalConfig,
    use_sparse: bool,
    use_subqueries: bool,
    use_hyde: bool,
    use_rrf: bool,
) -> Dict[str, Any]:
    selected_chunks, selected_embs, metrics, row = _run_policy_mode(
        mode_name=mode_name,
        query=query,
        chunks=chunks,
        embs=embs,
        embed_fn=embed_fn,
        config=config,
        use_sparse=use_sparse,
        use_subqueries=use_subqueries,
        use_hyde=use_hyde,
        use_rrf=use_rrf,
    )
    return {
        "selected_chunks": selected_chunks,
        "selected_embs": selected_embs,
        "metrics": metrics,
        "row": row,
        "config": config,
        "mode_args": {
            "use_sparse": use_sparse,
            "use_subqueries": use_subqueries,
            "use_hyde": use_hyde,
            "use_rrf": use_rrf,
        },
    }


def _variant_row_from_result(label: str, result: Dict[str, Any]) -> Dict[str, Any]:
    row = dict(result["row"])
    row["variant"] = label
    row["residual_target_068_met"] = bool(row.get("residual_final", 999) <= 0.68)
    row["constraints_met"] = bool(
        row.get("redundancy_mean", 999) <= 0.55
        and row.get("redundancy_max", 999) <= 0.75
        and row.get("selected_count", 999) <= 6
    )
    return row


def _choose_best_result(results: List[Dict[str, Any]], config: OARetrievalConfig) -> Dict[str, Any]:
    """
    Elige menor residual con redundancia controlada.
    Criterio primario: redundancy_mean <= 0.60.
    Criterio secundario: si hay empate, mayor ILD.
    """
    admissible = [
        r for r in results
        if float(r["metrics"].get("mean_redundancy_cosine", 0.0)) <= 0.60
    ]
    pool = admissible if admissible else results

    return sorted(
        pool,
        key=lambda r: (
            float(r["metrics"].get("residual_norm_final", 999.0)),
            -float(r["metrics"].get("ild_cosine", 0.0)),
        )
    )[0]


def _choose_best_balanced_variant(variant_results: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not variant_results:
        return None

    # Preferir variantes que cumplan el objetivo ideal y restricciones.
    ideal = [
        r for r in variant_results
        if float(r["metrics"].get("residual_norm_final", 999.0)) <= 0.68
        and float(r["metrics"].get("mean_redundancy_cosine", 999.0)) <= 0.55
        and float(r["metrics"].get("max_redundancy_cosine", 999.0)) <= 0.75
        and int(r["metrics"].get("selected_count", r["metrics"].get("top_k_final_adaptive", 999))) <= 6
    ]
    if ideal:
        return sorted(ideal, key=lambda r: (float(r["metrics"].get("residual_norm_final", 999.0)), -float(r["metrics"].get("ild_cosine", 0.0))))[0]

    # Si no hay ideal, elegir la mejor con restricciones de redundancia.
    constrained = [
        r for r in variant_results
        if float(r["metrics"].get("mean_redundancy_cosine", 999.0)) <= 0.55
        and float(r["metrics"].get("max_redundancy_cosine", 999.0)) <= 0.75
        and int(r["metrics"].get("selected_count", r["metrics"].get("top_k_final_adaptive", 999))) <= 6
    ]
    if constrained:
        return sorted(constrained, key=lambda r: (float(r["metrics"].get("residual_norm_final", 999.0)), -float(r["metrics"].get("ild_cosine", 0.0))))[0]

    return sorted(variant_results, key=lambda r: (float(r["metrics"].get("residual_norm_final", 999.0)), -float(r["metrics"].get("ild_cosine", 0.0))))[0]


def adaptive_oa_auto_modes(
    query: str,
    chunks: Sequence[str],
    embs: np.ndarray,
    embed_fn,
    config: OARetrievalConfig = DEFAULT_OA_CONFIG,
) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
    """
    Política automática calibrada:
    1. coverage_first: dense + sparse + OA.
    2. balanced: dense + sparse + subqueries + RRF + OA.
    3. balanced variants: se prueban para buscar margen residual < 0.68.
    4. expanded: con HyDE solo si coverage_first/balanced/variantes fallan.
    """
    if chunks is None or len(chunks) == 0:
        raise ValueError("chunks no puede estar vacío.")

    chunks = list(chunks)
    embs = as_float32_matrix(embs)

    prod_cfg = make_residual_priority_config(config)
    current_cfg = make_current_formula_config(config)

    executed: List[Dict[str, Any]] = []
    formula_comparison: List[Dict[str, Any]] = []

    # Comparación de fórmula anterior contra la productiva en coverage_first.
    try:
        current_formula_result = _run_policy_mode_with_info(
            mode_name="coverage_first / fórmula actual",
            query=query,
            chunks=chunks,
            embs=embs,
            embed_fn=embed_fn,
            config=current_cfg,
            use_sparse=True,
            use_subqueries=False,
            use_hyde=False,
            use_rrf=False,
        )
        current_formula_result["row"]["formula"] = "0.55 relevance + 0.20 delta + 0.15 aspect - 0.10 redundancy"
        formula_comparison.append(dict(current_formula_result["row"]))
    except Exception as e:
        formula_comparison.append({"mode": "coverage_first / fórmula actual", "error": str(e)})

    coverage = _run_policy_mode_with_info(
        mode_name="coverage_first",
        query=query,
        chunks=chunks,
        embs=embs,
        embed_fn=embed_fn,
        config=prod_cfg,
        use_sparse=True,
        use_subqueries=False,
        use_hyde=False,
        use_rrf=False,
    )
    coverage["row"]["formula"] = "0.45 relevance + 0.35 delta + 0.10 aspect - 0.10 redundancy"
    formula_comparison.append(dict(coverage["row"]))
    executed.append(coverage)

    balanced_results: List[Dict[str, Any]] = []
    balanced_variant_rows: List[Dict[str, Any]] = []
    hyde_executed_for_selection = False
    hyde_available_for_audit = True
    hyde_used_in_selected_mode = False
    hyde_skip_reason = "HyDE no usado para selección: coverage_first ya controló residual."

    # Ejecutar balanced si coverage_first no controla o si queda con poco margen.
    coverage_residual = float(coverage["metrics"].get("residual_norm_final", 999.0))
    if coverage_residual > config.alert_residual or coverage_residual > 0.68:
        balanced_base = _run_policy_mode_with_info(
            mode_name="balanced",
            query=query,
            chunks=chunks,
            embs=embs,
            embed_fn=embed_fn,
            config=prod_cfg,
            use_sparse=True,
            use_subqueries=True,
            use_hyde=False,
            use_rrf=True,
        )
        balanced_results.append(balanced_base)
        executed.append(balanced_base)

        # Variantes del modo balanced.
        variant_specs = [
            ("A) balanced top_k_max=6", replace(prod_cfg, top_k_max=6)),
            ("B) balanced min_delta_residual=0.004", replace(prod_cfg, min_delta_residual=0.004)),
            ("C) balanced residual_gain_weight=0.40 relevance_weight=0.40", replace(
                prod_cfg,
                score_w_relevance=0.40,
                score_w_delta_residual=0.40,
                score_w_aspect_coverage=0.10,
                score_w_redundancy=0.10,
            )),
            ("D) balanced max_redundancy_cosine=0.75", replace(prod_cfg, max_redundancy_cosine=0.75)),
        ]

        for label, variant_cfg in variant_specs:
            try:
                result = _run_policy_mode_with_info(
                    mode_name=label,
                    query=query,
                    chunks=chunks,
                    embs=embs,
                    embed_fn=embed_fn,
                    config=variant_cfg,
                    use_sparse=True,
                    use_subqueries=True,
                    use_hyde=False,
                    use_rrf=True,
                )
                balanced_results.append(result)
                balanced_variant_rows.append(_variant_row_from_result(label, result))
            except Exception as e:
                balanced_variant_rows.append({"variant": label, "error": str(e)})

        # Si alguna variante balanceada mejora, incluirla como candidata productiva.
        best_balanced_variant = _choose_best_balanced_variant([r for r in balanced_results if r["row"].get("mode", "").startswith(("balanced", "A)", "B)", "C)", "D)"))])
        if best_balanced_variant is not None and best_balanced_variant not in executed:
            executed.append(best_balanced_variant)

        best_balanced_residual = min(float(r["metrics"].get("residual_norm_final", 999.0)) for r in balanced_results) if balanced_results else 999.0
        if best_balanced_residual > config.alert_residual:
            expanded = _run_policy_mode_with_info(
                mode_name="expanded",
                query=query,
                chunks=chunks,
                embs=embs,
                embed_fn=embed_fn,
                config=prod_cfg,
                use_sparse=True,
                use_subqueries=True,
                use_hyde=True,
                use_rrf=True,
            )
            executed.append(expanded)
            hyde_executed_for_selection = True
            hyde_skip_reason = "HyDE usado como fallback porque coverage_first y balanced no controlaron residual."
        else:
            hyde_skip_reason = "HyDE no usado para selección: balanced o una variante balanceada controló residual."

    chosen = _choose_best_result(executed, config)
    selected_chunks = chosen["selected_chunks"]
    selected_embs = chosen["selected_embs"]
    metrics = chosen["metrics"]
    chosen_row = chosen["row"]
    chosen_config = chosen["config"]
    chosen_mode_args = chosen["mode_args"]

    hyde_used_in_selected_mode = bool(chosen_mode_args.get("use_hyde", False))

    # Diagnóstico min_delta=0.003 sobre el mismo modo/fuentes del modo seleccionado.
    try:
        diag_cfg = replace(chosen_config, min_delta_residual=0.003)
        diag = _run_policy_mode_with_info(
            mode_name=f"{chosen_row.get('mode', '')} / diagnóstico min_delta=0.003",
            query=query,
            chunks=chunks,
            embs=embs,
            embed_fn=embed_fn,
            config=diag_cfg,
            **chosen_mode_args,
        )
        metrics["diagnostic_min_delta_003"] = {
            "min_delta_residual": 0.003,
            "residual_final": float(diag["metrics"].get("residual_norm_final", 0.0)),
            "top_k_final": int(diag["metrics"].get("top_k_final_adaptive", 0)),
            "redundancia_media": float(diag["metrics"].get("mean_redundancy_cosine", 0.0)),
            "redundancia_maxima": float(diag["metrics"].get("max_redundancy_cosine", 0.0)),
            "similitud_media": float(diag["metrics"].get("sim_q_ctx_mean", 0.0)),
            "ild_cosine": float(diag["metrics"].get("ild_cosine", 0.0)),
            "selected_mode_reused": chosen_row.get("mode", ""),
        }
    except Exception as e:
        metrics["diagnostic_min_delta_003"] = {"error": str(e)}

    mode_rows = [r["row"] for r in executed]

    # Mantener campos de deduplicación coherentes para el modo realmente elegido.
    metrics["diagnostic_summary"] = {
        **_candidate_info_to_diagnostic(
            {
                "candidates_before_dedup": chosen_row.get("candidates_before_dedup", chosen_row.get("total_candidates", 0)),
                "unique_after_exact_dedup": chosen_row.get("unique_after_exact_dedup", chosen_row.get("unique_candidates", 0)),
                "unique_after_semantic_dedup": chosen_row.get("unique_after_semantic_dedup", chosen_row.get("unique_candidates", 0)),
                "pool_fused_used": chosen_row.get("pool_fused_used", 0),
                "duplicates_removed_by_id": chosen_row.get("duplicates_removed_by_id", 0),
                "duplicates_removed_by_text_hash": chosen_row.get("duplicates_removed_by_text_hash", 0),
                "semantic_duplicates_removed": chosen_row.get("semantic_duplicates_removed", 0),
            },
            metrics,
            config,
        ),
        "retrieval_ceiling": int(len(chunks)),
        "fused_pool_target": int(config.pool_total_fused),
        "fused_pool_achieved_ratio": float(chosen_row.get("pool_fused_used", 0) / max(1, config.pool_total_fused)),
    }

    metrics["retrieval_mode_policy"] = {
        "chosen_mode": chosen_row.get("mode", ""),
        "hyde_available_for_audit": bool(hyde_available_for_audit),
        "hyde_executed": bool(hyde_executed_for_selection),
        "hyde_executed_for_selection": bool(hyde_executed_for_selection),
        "hyde_used_in_selected_mode": bool(hyde_used_in_selected_mode),
        "hyde_skip_reason": hyde_skip_reason,
        "selection_rule": "menor residual_final con redundancy_mean <= 0.60; empate por mayor ILD",
        "variant_rule": "se prefiere residual_final <= 0.68 con redundancy_mean <= 0.55, redundancy_max <= 0.75 y selected_count <= 6",
        "productive_formula": "0.45 relevance + 0.35 delta_residual + 0.10 aspect_coverage - 0.10 redundancy",
        "previous_formula": "0.55 relevance + 0.20 delta_residual + 0.15 aspect_coverage - 0.10 redundancy",
        "aspect_saturation_cap_per_chunk": float(chosen_config.aspect_saturation_cap_per_chunk),
    }
    metrics["retrieval_mode_comparison"] = mode_rows
    metrics["balanced_variant_comparison"] = balanced_variant_rows
    metrics["scoring_formula_comparison"] = formula_comparison
    metrics["retrieval_expanded"] = bool(hyde_executed_for_selection)
    metrics["retrieval_ceiling"] = int(len(chunks))
    metrics["fused_pool_target"] = int(config.pool_total_fused)
    metrics["fused_pool_achieved_ratio"] = float(chosen_row.get("pool_fused_used", 0) / max(1, config.pool_total_fused))
    metrics["alert_residual_triggered"] = bool(metrics.get("residual_norm_final", 0.0) > config.alert_residual)

    if metrics.get("residual_norm_final", 0.0) > config.alert_residual:
        metrics.setdefault("warnings", []).append({
            "type": "auto_modes_residual_still_high",
            "message": (
                f"Ningún modo automático dejó residual_final <= {config.alert_residual:.2f}. "
                f"Modo elegido: {chosen_row.get('mode', '')}, residual_final={metrics.get('residual_norm_final', 0.0):.4f}."
            ),
        })

    if metrics.get("residual_norm_final", 0.0) > 0.68:
        metrics.setdefault("warnings", []).append({
            "type": "residual_margin_low",
            "message": (
                f"El modo automático controla la alerta, pero residual_final={metrics.get('residual_norm_final', 0.0):.4f} "
                f"queda por encima del objetivo de margen 0.68."
            ),
        })

    return selected_chunks, selected_embs, metrics


# ============================================================
# Override final: política automática con logging consistente y selección final calibrada
# ============================================================

def _source_counts_from_audit(audit: Dict[str, Dict[str, int]]) -> Dict[str, int]:
    return {
        group: int((audit or {}).get(group, {}).get("candidates_returned", 0))
        for group in ["dense_original", "dense_subqueries", "sparse_original", "sparse_subqueries", "hyde"]
    }


def _unique_sources_from_audit(audit: Dict[str, Dict[str, int]]) -> Dict[str, int]:
    return {
        "dense_original_unique": int((audit or {}).get("dense_original", {}).get("unique_chunk_ids_returned", 0)),
        "dense_subqueries_unique": int((audit or {}).get("dense_subqueries", {}).get("unique_chunk_ids_returned", 0)),
        "sparse_original_unique": int((audit or {}).get("sparse_original", {}).get("unique_chunk_ids_returned", 0)),
        "sparse_subqueries_unique": int((audit or {}).get("sparse_subqueries", {}).get("unique_chunk_ids_returned", 0)),
        "hyde_unique": int((audit or {}).get("hyde", {}).get("unique_chunk_ids_returned", 0)),
    }


def _sync_metrics_with_chosen_row(metrics: Dict[str, Any], chosen_row: Dict[str, Any], config: OARetrievalConfig) -> Dict[str, Any]:
    """Alinea todos los bloques de logging con el modo realmente elegido."""
    candidates_before = int(chosen_row.get("candidates_before_dedup", chosen_row.get("total_candidates", 0)))
    exact_unique = int(chosen_row.get("unique_after_exact_dedup", chosen_row.get("unique_candidates", 0)))
    semantic_unique = int(chosen_row.get("unique_after_semantic_dedup", chosen_row.get("unique_candidates", 0)))
    pool_used = int(chosen_row.get("pool_fused_used", 0))
    dup_id = int(chosen_row.get("duplicates_removed_by_id", 0))
    dup_text = int(chosen_row.get("duplicates_removed_by_text_hash", 0))
    dup_sem = int(chosen_row.get("semantic_duplicates_removed", 0))

    metrics["candidates_before_dedup"] = candidates_before
    metrics["unique_candidates_before_dedup"] = candidates_before
    metrics["unique_after_exact_dedup"] = exact_unique
    metrics["unique_after_semantic_dedup"] = semantic_unique
    metrics["unique_candidates_after_dedup"] = semantic_unique
    metrics["pool_fused_used"] = pool_used
    metrics["pool_fused"] = pool_used
    metrics["duplicates_removed_by_id"] = dup_id
    metrics["duplicates_removed_by_text_hash"] = dup_text
    metrics["semantic_duplicates_removed"] = dup_sem
    metrics["exact_duplicate_removed_by_id"] = dup_id
    metrics["exact_duplicate_removed_by_text_hash"] = dup_text
    metrics["semantic_duplicate_removed_by_cosine"] = dup_sem
    metrics["semantic_dedup_threshold"] = float(metrics.get("semantic_dedup_threshold", SEMANTIC_DEDUP_THRESHOLD))

    audit = metrics.get("source_retrieval_audit", {}) or {}
    metrics["source_counts"] = _source_counts_from_audit(audit)
    metrics["unique_by_source_after_rrf"] = _unique_sources_from_audit(audit)

    metrics["diagnostic_summary"] = {
        "candidates_before_dedup": candidates_before,
        "unique_after_exact_dedup": exact_unique,
        "unique_after_semantic_dedup": semantic_unique,
        "pool_fused_used": pool_used,
        "duplicates_removed_by_id": dup_id,
        "duplicates_removed_by_text_hash": dup_text,
        "semantic_duplicates_removed": dup_sem,
        "selected_count": int(metrics.get("selected_count", metrics.get("top_k_final_adaptive", 0))),
        "residual_final": float(metrics.get("residual_norm_final", 0.0)),
        "alert_residual_triggered": bool(metrics.get("residual_norm_final", 0.0) > config.alert_residual),
        "semantic_dedup_threshold": float(metrics.get("semantic_dedup_threshold", SEMANTIC_DEDUP_THRESHOLD)),
        "retrieval_ceiling": int(metrics.get("retrieval_ceiling", 0)),
        "fused_pool_target": int(config.pool_total_fused),
        "fused_pool_achieved_ratio": float(pool_used / max(1, int(config.pool_total_fused))),
    }
    return metrics


def _balanced_variant_specs(prod_cfg: OARetrievalConfig):
    return [
        ("A) balanced top_k_max=6", replace(prod_cfg, top_k_max=6)),
        ("B) balanced min_delta_residual=0.004", replace(prod_cfg, min_delta_residual=0.004)),
        ("C) balanced residual_gain_weight=0.40 relevance_weight=0.40", replace(
            prod_cfg,
            score_w_relevance=0.40,
            score_w_delta_residual=0.40,
            score_w_aspect_coverage=0.10,
            score_w_redundancy=0.10,
        )),
        ("D) balanced max_redundancy_cosine=0.75", replace(prod_cfg, max_redundancy_cosine=0.75)),
    ]


def adaptive_oa_auto_modes(
    query: str,
    chunks: Sequence[str],
    embs: np.ndarray,
    embed_fn,
    config: OARetrievalConfig = DEFAULT_OA_CONFIG,
) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
    """
    Política automática final:
    - coverage_first como primer filtro.
    - balanced y variantes calibradas cuando falta margen residual.
    - expanded/HyDE solo si los modos anteriores fallan.
    - logging de deduplicación, fuentes y diagnóstico siempre sincronizado con el modo elegido.
    """
    if chunks is None or len(chunks) == 0:
        raise ValueError("chunks no puede estar vacío.")

    chunks = list(chunks)
    embs = as_float32_matrix(embs)
    prod_cfg = make_residual_priority_config(config)
    current_cfg = make_current_formula_config(config)

    executed: List[Dict[str, Any]] = []
    formula_comparison: List[Dict[str, Any]] = []
    balanced_variant_rows: List[Dict[str, Any]] = []
    balanced_results: List[Dict[str, Any]] = []

    # Fórmula anterior vs fórmula productiva sobre coverage_first.
    try:
        current_formula_result = _run_policy_mode_with_info(
            mode_name="coverage_first / fórmula actual",
            query=query,
            chunks=chunks,
            embs=embs,
            embed_fn=embed_fn,
            config=current_cfg,
            use_sparse=True,
            use_subqueries=False,
            use_hyde=False,
            use_rrf=False,
        )
        current_formula_result["row"]["formula"] = "0.55 relevance + 0.20 delta + 0.15 aspect - 0.10 redundancy"
        formula_comparison.append(dict(current_formula_result["row"]))
    except Exception as e:
        formula_comparison.append({"mode": "coverage_first / fórmula actual", "error": str(e)})

    coverage = _run_policy_mode_with_info(
        mode_name="coverage_first",
        query=query,
        chunks=chunks,
        embs=embs,
        embed_fn=embed_fn,
        config=prod_cfg,
        use_sparse=True,
        use_subqueries=False,
        use_hyde=False,
        use_rrf=False,
    )
    coverage["row"]["formula"] = "0.45 relevance + 0.35 delta + 0.10 aspect - 0.10 redundancy"
    formula_comparison.append(dict(coverage["row"]))
    executed.append(coverage)

    hyde_available_for_audit = True
    hyde_executed_for_selection = False
    hyde_skip_reason = "HyDE no usado para selección: coverage_first ya controló residual con margen suficiente."

    coverage_residual = float(coverage["metrics"].get("residual_norm_final", 999.0))
    if coverage_residual > config.alert_residual or coverage_residual > 0.68:
        balanced_base = _run_policy_mode_with_info(
            mode_name="balanced",
            query=query,
            chunks=chunks,
            embs=embs,
            embed_fn=embed_fn,
            config=prod_cfg,
            use_sparse=True,
            use_subqueries=True,
            use_hyde=False,
            use_rrf=True,
        )
        balanced_results.append(balanced_base)
        executed.append(balanced_base)

        for label, variant_cfg in _balanced_variant_specs(prod_cfg):
            try:
                result = _run_policy_mode_with_info(
                    mode_name=label,
                    query=query,
                    chunks=chunks,
                    embs=embs,
                    embed_fn=embed_fn,
                    config=variant_cfg,
                    use_sparse=True,
                    use_subqueries=True,
                    use_hyde=False,
                    use_rrf=True,
                )
                balanced_results.append(result)
                balanced_variant_rows.append(_variant_row_from_result(label, result))
                # Todas las variantes son candidatas reales para el selector automático.
                executed.append(result)
            except Exception as e:
                balanced_variant_rows.append({"variant": label, "error": str(e)})

        best_balanced_residual = min(float(r["metrics"].get("residual_norm_final", 999.0)) for r in balanced_results) if balanced_results else 999.0
        if best_balanced_residual > config.alert_residual:
            expanded = _run_policy_mode_with_info(
                mode_name="expanded",
                query=query,
                chunks=chunks,
                embs=embs,
                embed_fn=embed_fn,
                config=prod_cfg,
                use_sparse=True,
                use_subqueries=True,
                use_hyde=True,
                use_rrf=True,
            )
            executed.append(expanded)
            hyde_executed_for_selection = True
            hyde_skip_reason = "HyDE usado como fallback porque coverage_first/balanced/variantes no controlaron residual."
        else:
            hyde_skip_reason = "HyDE no usado para selección: balanced o una variante balanceada controló el residual."

    chosen = _choose_best_result(executed, config)
    selected_chunks = chosen["selected_chunks"]
    selected_embs = chosen["selected_embs"]
    metrics = chosen["metrics"]
    chosen_row = chosen["row"]
    chosen_config = chosen["config"]
    chosen_mode_args = chosen["mode_args"]

    hyde_used_in_selected_mode = bool(chosen_mode_args.get("use_hyde", False))

    # Diagnóstico min_delta=0.003: reutiliza el mismo modo/fuentes/candidatos lógicos.
    try:
        diag_cfg = replace(chosen_config, min_delta_residual=0.003)
        diag = _run_policy_mode_with_info(
            mode_name=f"{chosen_row.get('mode', '')} / diagnóstico min_delta=0.003",
            query=query,
            chunks=chunks,
            embs=embs,
            embed_fn=embed_fn,
            config=diag_cfg,
            **chosen_mode_args,
        )
        metrics["diagnostic_min_delta_003"] = {
            "min_delta_residual": 0.003,
            "residual_final": float(diag["metrics"].get("residual_norm_final", 0.0)),
            "top_k_final": int(diag["metrics"].get("top_k_final_adaptive", 0)),
            "redundancia_media": float(diag["metrics"].get("mean_redundancy_cosine", 0.0)),
            "redundancia_maxima": float(diag["metrics"].get("max_redundancy_cosine", 0.0)),
            "similitud_media": float(diag["metrics"].get("sim_q_ctx_mean", 0.0)),
            "ild_cosine": float(diag["metrics"].get("ild_cosine", 0.0)),
            "selected_mode_reused": chosen_row.get("mode", ""),
        }
    except Exception as e:
        metrics["diagnostic_min_delta_003"] = {"error": str(e)}

    mode_rows = [r["row"] for r in executed]
    metrics = _sync_metrics_with_chosen_row(metrics, chosen_row, config)
    metrics["retrieval_ceiling"] = int(len(chunks))
    metrics["fused_pool_target"] = int(config.pool_total_fused)
    metrics["fused_pool_achieved_ratio"] = float(metrics.get("pool_fused_used", 0) / max(1, config.pool_total_fused))

    metrics["retrieval_mode_policy"] = {
        "chosen_mode": chosen_row.get("mode", ""),
        "hyde_available_for_audit": bool(hyde_available_for_audit),
        "hyde_executed": bool(hyde_executed_for_selection),
        "hyde_executed_for_selection": bool(hyde_executed_for_selection),
        "hyde_used_in_selected_mode": bool(hyde_used_in_selected_mode),
        "hyde_skip_reason": hyde_skip_reason,
        "selection_rule": "menor residual_final con redundancy_mean <= 0.60; empate por mayor ILD",
        "variant_rule": "preferir residual_final <= 0.68; redundancy_mean <= 0.55; redundancy_max <= 0.75; selected_count <= 6; empate por mayor ILD",
        "productive_formula": "0.45 relevance + 0.35 delta_residual + 0.10 aspect_coverage - 0.10 redundancy",
        "previous_formula": "0.55 relevance + 0.20 delta_residual + 0.15 aspect_coverage - 0.10 redundancy",
        "aspect_saturation_cap_per_chunk": float(chosen_config.aspect_saturation_cap_per_chunk),
    }
    metrics["retrieval_mode_comparison"] = mode_rows
    metrics["balanced_variant_comparison"] = balanced_variant_rows
    metrics["scoring_formula_comparison"] = formula_comparison
    metrics["retrieval_expanded"] = bool(hyde_executed_for_selection)
    metrics["alert_residual_triggered"] = bool(metrics.get("residual_norm_final", 0.0) > config.alert_residual)

    if metrics.get("residual_norm_final", 0.0) > config.alert_residual:
        metrics.setdefault("warnings", []).append({
            "type": "auto_modes_residual_still_high",
            "message": (
                f"Ningún modo automático dejó residual_final <= {config.alert_residual:.2f}. "
                f"Modo elegido: {chosen_row.get('mode', '')}, residual_final={metrics.get('residual_norm_final', 0.0):.4f}."
            ),
        })
    elif metrics.get("residual_norm_final", 0.0) > 0.68:
        metrics.setdefault("warnings", []).append({
            "type": "residual_margin_low",
            "message": (
                f"El modo automático controla la alerta, pero residual_final={metrics.get('residual_norm_final', 0.0):.4f} "
                f"queda por encima del objetivo preferente 0.68."
            ),
        })

    return selected_chunks, selected_embs, metrics
