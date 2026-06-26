from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from huggingface_hub import InferenceClient
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

try:
    from openpyxl import Workbook
except Exception:  # pragma: no cover
    Workbook = None

from oa_retrieval import (
    OARetrievalConfig,
    adaptive_oa_auto_modes,
    compute_baseline_dense_metrics,
    cosine_similarity,
)

# ============================================================
# Configuración general
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"
RESOURCES_DIR = DATA_DIR / "resources"
INDEX_DIR = DATA_DIR / "index"
QUESTIONS_DIR = DATA_DIR / "questions"
FLASHCARDS_DIR = DATA_DIR / "flashcards"
SESSIONS_DIR = DATA_DIR / "sessions"
REVIEWS_DIR = DATA_DIR / "reviews"
CONSENT_DIR = DATA_DIR / "consent"
EXPORTS_DIR = DATA_DIR / "exports"

for directory in [
    RESOURCES_DIR,
    INDEX_DIR,
    QUESTIONS_DIR,
    FLASHCARDS_DIR,
    SESSIONS_DIR,
    REVIEWS_DIR,
    CONSENT_DIR,
    EXPORTS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

HF_MODEL = os.getenv("HF_MODEL", "meta-llama/Llama-4-Scout-17B-16E-Instruct")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
STRICT_LLM_GENERATION = os.getenv("STRICT_LLM_GENERATION", "true").strip().lower() not in {"0", "false", "no", "off"}
MAX_OPTIONS_PER_QUESTION = 5

OA_CONFIG = OARetrievalConfig(
    pool_dense=60,
    pool_sparse=60,
    pool_hyde=30,
    pool_total_fused=120,
    rrf_k=60,
    rerank_top_n=120,
    top_k_min=1,
    top_k_max=6,
    lambda_relevance=0.85,
    redundancy_penalty=0.25,
    min_delta_residual=0.008,
    target_residual=0.60,
    alert_residual=0.70,
    max_redundancy_cosine=0.88,
    reject_non_positive_score=True,
    aspect_threshold=0.85,
    evidence_required_for_aspect=True,
    enable_expanded_retrieval=True,
    expanded_pool_dense=90,
    expanded_pool_sparse=90,
    expanded_pool_hyde=50,
    expanded_pool_total_fused=150,
    expanded_rerank_top_n=150,
)

ALLOWED_LICENSES = {"CC BY", "CC BY-SA", "CC BY-NC", "CC BY-NC-SA", "CC0", "Dominio Público"}

DISCLAIMER_TEXT = (
    "Este sistema genera materiales educativos de apoyo a partir del recurso cargado. "
    "Las preguntas, respuestas, justificaciones y flashcards pueden contener errores u omisiones, "
    "por lo que deben ser revisadas por el profesorado antes de usarse formalmente. "
    "El sistema no sustituye el juicio docente ni realiza decisiones académicas automáticas."
)

CONSENT_TEXT = (
    "Consiento participar en una prueba de un sistema de generación adaptativa de materiales de estudio "
    "y evaluación basado en recursos educativos abiertos. Entiendo que mis interacciones podrán registrarse "
    "con fines de investigación, mejora técnica y análisis de funcionamiento, sin utilizarse para decisiones "
    "académicas automáticas."
)

app = FastAPI(title="OA Magenta · Llama 4 + Orthogonal Attention")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Carga global del modelo de embeddings. En Docker/HF Spaces se descarga en el primer arranque.
embedder = SentenceTransformer(EMBEDDING_MODEL)


# ============================================================
# Utilidades generales
# ============================================================

def now_iso() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def clean_text(text: str) -> str:
    text = str(text or "")
    text = re.sub(r"([a-záéíóúñ])[-¬]\s+([a-záéíóúñ])", r"\1\2", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def safe_filename(name: str) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", name or "archivo")
    return base[:120] or "archivo"


def read_docx_text(path: Path) -> str:
    doc = Document(str(path))
    return clean_text("\n".join(p.text for p in doc.paragraphs if p.text))


def read_pdf_text(path: Path) -> Tuple[str, Dict[str, Any]]:
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        page_text = clean_text(page.extract_text() or "")
        if page_text:
            pages.append({"page": i, "text": page_text, "characters": len(page_text)})
    text = clean_text("\n\n".join(f"[Página {p['page']}] {p['text']}" for p in pages))
    audit = {
        "total_pages": len(reader.pages),
        "pages_with_text": len(pages),
        "total_characters_extracted": len(text),
        "total_tokens_estimated": len(text.split()),
    }
    return text, audit


def read_file_text(path: Path) -> Tuple[str, Dict[str, Any]]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return read_pdf_text(path)
    if ext == ".docx":
        text = read_docx_text(path)
        return text, {"total_pages": 0, "pages_with_text": 0, "total_characters_extracted": len(text), "total_tokens_estimated": len(text.split())}
    text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
    return text, {"total_pages": 0, "pages_with_text": 0, "total_characters_extracted": len(text), "total_tokens_estimated": len(text.split())}


def chunk_text(text: str, max_words: int = 180, overlap_words: int = 40) -> List[str]:
    words = clean_text(text).split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]
    chunks = []
    step = max(1, max_words - overlap_words)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + max_words]).strip()
        if len(chunk.split()) >= 35:
            chunks.append(chunk)
        if start + max_words >= len(words):
            break
    return chunks


def embed_texts(texts: List[str]) -> np.ndarray:
    return embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def json_write(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def json_read(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_json_from_text(text: str) -> Dict[str, Any]:
    if not text:
        raise ValueError("La respuesta del modelo está vacía.")
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start:end + 1])
    raise ValueError("No se pudo extraer JSON válido de la respuesta del modelo.")


def normalize_answer_key(value: str, options_count: int) -> str:
    letters = list("ABCDE")[:options_count]
    value = str(value or "A").strip().upper()
    return value if value in letters else "A"


def to_jsonable(value: Any) -> Any:
    """Convierte métricas numpy/anidadas a estructuras serializables en JSON."""
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, set):
        return [to_jsonable(v) for v in sorted(value, key=lambda x: str(x))]
    return value



def normalize_questions_payload(payload: Dict[str, Any], num_questions: int, num_answers: int, difficulty: str) -> List[Dict[str, Any]]:
    questions_raw = payload.get("questions", [])
    if not isinstance(questions_raw, list) or not questions_raw:
        raise ValueError("El JSON del modelo debe incluir una lista no vacía llamada questions.")

    normalized = []
    letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    for idx, item in enumerate(questions_raw[:num_questions], start=1):
        question = clean_text(item.get("question") or item.get("prompt") or f"Pregunta {idx}")
        options_raw = item.get("options") or []
        clean_options = []
        for pos, option in enumerate(options_raw[:num_answers]):
            if isinstance(option, dict):
                text = clean_text(option.get("text") or option.get("option") or "")
            else:
                text = clean_text(str(option))
            if text:
                clean_options.append({"letter": letters[pos], "text": text})

        # Completa opciones en caso de que el modelo haya devuelto menos de las solicitadas.
        while len(clean_options) < num_answers:
            clean_options.append({
                "letter": letters[len(clean_options)],
                "text": "Una interpretación plausible, pero incompleta, de la idea evaluada.",
            })

        correct_letter = normalize_answer_key(item.get("correct_letter") or item.get("answer_key"), num_answers)
        normalized.append({
            "number": idx,
            "question_id": f"q_{idx:03d}",
            "question": question,
            "options": clean_options,
            "correct_letter": correct_letter,
            "justification": clean_text(item.get("justification") or item.get("answer_explanation") or "La respuesta correcta se deriva del contexto recuperado."),
            "difficulty": clean_text(item.get("difficulty") or difficulty),
            "cognitive_level": clean_text(item.get("cognitive_level") or "comprensión/aplicación"),
        })
    return normalized


def normalize_flashcards_payload(payload: Dict[str, Any], n_cards: int) -> List[Dict[str, Any]]:
    cards_raw = payload.get("cards", [])
    if not isinstance(cards_raw, list) or not cards_raw:
        raise ValueError("El JSON del modelo debe incluir una lista no vacía llamada cards.")
    cards = []
    for idx, card in enumerate(cards_raw[:n_cards], start=1):
        if not isinstance(card, dict):
            continue
        front = clean_text(card.get("front") or card.get("question") or "")
        back = clean_text(card.get("back") or card.get("answer") or "")
        if front and back:
            cards.append({"number": idx, "front": front, "back": back})
    if not cards:
        raise ValueError("No se obtuvieron flashcards válidas.")
    return cards


# ============================================================
# Rutas de persistencia
# ============================================================

def resource_meta_path(resource_id: str) -> Path:
    return RESOURCES_DIR / f"{resource_id}.json"


def resource_index_path(resource_id: str) -> Path:
    return INDEX_DIR / f"{resource_id}.npz"


def question_packet_path(question_id: str) -> Path:
    return QUESTIONS_DIR / f"{question_id}.json"


def flashcards_packet_path(flashcards_id: str) -> Path:
    return FLASHCARDS_DIR / f"{flashcards_id}.json"


def session_path(session_id: str) -> Path:
    return SESSIONS_DIR / f"{session_id}.json"



def review_path(question_id: str) -> Path:
    return REVIEWS_DIR / f"{question_id}.json"


def consent_path(session_id: str) -> Path:
    return CONSENT_DIR / f"{session_id}.json"


# ============================================================
# Hugging Face / Llama 4
# ============================================================

def require_hf_token() -> str:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not token and STRICT_LLM_GENERATION:
        raise HTTPException(
            status_code=503,
            detail=(
                "HF_TOKEN no está configurado. Agrega HF_TOKEN como variable de entorno o secret de Docker/Hugging Face Spaces."
            ),
        )
    return token or ""


def call_llama4(system_prompt: str, user_prompt: str, max_tokens: int = 2600, temperature: float = 0.20) -> str:
    token = require_hf_token()
    if not token:
        raise RuntimeError("HF_TOKEN no configurado y STRICT_LLM_GENERATION está desactivado.")
    client = InferenceClient(api_key=token)
    completion = client.chat.completions.create(
        model=HF_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    message = completion.choices[0].message
    if hasattr(message, "content"):
        return message.content
    if isinstance(message, dict):
        return str(message.get("content", ""))
    return str(message)


# ============================================================
# Indexación y recuperación OA
# ============================================================

def build_index_for_resource(resource_id: str, file_path: Path) -> Dict[str, Any]:
    text, audit = read_file_text(file_path)
    if len(text.split()) < 50:
        raise ValueError("El archivo no produjo suficiente texto seleccionable. Revisa que no sea un PDF escaneado.")
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("No se pudieron crear fragmentos del recurso.")
    embs = embed_texts(chunks)
    np.savez_compressed(
        resource_index_path(resource_id),
        chunks=np.array(chunks, dtype=object),
        embs=embs,
        embedding_model=EMBEDDING_MODEL,
        chunk_max_words=180,
        chunk_overlap_words=40,
    )
    return {
        "text_audit": audit,
        "total_chunks_created": len(chunks),
        "total_chunks_indexed_dense": int(len(embs)),
        "embedding_model": EMBEDDING_MODEL,
    }


def load_index_for_resource(resource_id: str) -> Tuple[List[str], np.ndarray]:
    path = resource_index_path(resource_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="No existe índice semántico para ese recurso.")
    data = np.load(path, allow_pickle=True)
    return data["chunks"].tolist(), np.asarray(data["embs"], dtype=np.float32)


def retrieve_with_oa(resource_id: str, query: str) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
    chunks, embs = load_index_for_resource(resource_id)
    selected_chunks, selected_embs, oa_metrics = adaptive_oa_auto_modes(
        query=query,
        chunks=chunks,
        embs=embs,
        embed_fn=embed_texts,
        config=OA_CONFIG,
    )
    query_emb = embed_texts([query])[0]
    baseline_k = max(1, min(len(selected_chunks) or 3, len(chunks)))
    baseline_metrics = compute_baseline_dense_metrics(query_emb=query_emb, chunks=chunks, embs=embs, k=baseline_k)
    oa_metrics.setdefault("sim_q_ctx_mean", float(np.mean([cosine_similarity(query_emb, e) for e in selected_embs])) if len(selected_embs) else 0.0)
    comparison = {"baseline": compact_metrics(baseline_metrics), "oa": compact_metrics(oa_metrics)}
    metrics = {
        "selected_metrics": compact_metrics(oa_metrics),
        "comparison_metrics": comparison,
        "orthogonal_attention_scope": "retrieval_reranking_before_generation",
        "orthogonal_attention_applied": True,
        "orthogonal_attention_trace_steps": len(oa_metrics.get("trace", [])) if isinstance(oa_metrics, dict) else 0,
    }
    return selected_chunks, selected_embs, metrics


def compact_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    keys = [
        "method",
        "retrieval_mode",
        "sim_q_ctx_mean",
        "ild_cosine",
        "mean_redundancy_cosine",
        "max_redundancy_cosine",
        "residual_norm_initial",
        "residual_norm_final",
        "selected_count",
        "top_k_final_adaptive",
        "pool_fused_used",
        "pool_fused_before_cap",
        "pool_fused_after_cap",
        "candidates_before_dedup",
        "unique_candidates_before_dedup",
        "unique_after_exact_dedup",
        "unique_after_semantic_dedup",
        "exact_duplicate_removed_by_id",
        "exact_duplicate_removed_by_text_hash",
        "semantic_duplicate_removed_by_cosine",
        "semantic_dedup_threshold",
        "alert_residual_triggered",
        "retrieval_expanded",
        "source_counts",
        "unique_by_source_after_rrf",
        "source_retrieval_audit",
        "retrieval_mode_policy",
        "retrieval_mode_comparison",
        "expanded_attempt_residual",
        "first_pass_before_expansion",
    ]
    out = {}
    for key in keys:
        if key in metrics:
            value = metrics[key]
            out[key] = to_jsonable(value)
    if "residual_norm_initial" in out and "residual_norm_final" in out:
        try:
            out["residual_reduction"] = float(out["residual_norm_initial"]) - float(out["residual_norm_final"])
        except Exception:
            out["residual_reduction"] = 0.0
    if "trace" in metrics:
        out["trace"] = to_jsonable(metrics.get("trace", [])[:10])
        out["trace_steps"] = len(metrics.get("trace", [])) if isinstance(metrics.get("trace", []), list) else 0
    if "warnings" in metrics:
        out["warnings"] = to_jsonable(metrics.get("warnings", []))
    return out


def build_context(selected_chunks: List[str], max_chars: int = 9500) -> str:
    blocks = []
    total = 0
    for idx, chunk in enumerate(selected_chunks, start=1):
        clean = re.sub(r"\[Página\s+\d+\]", "", clean_text(chunk), flags=re.IGNORECASE)
        block = f"[Contexto {idx}]\n{clean}"
        if total + len(block) > max_chars:
            break
        blocks.append(block)
        total += len(block)
    return "\n\n".join(blocks)


# ============================================================
# Generación académica
# ============================================================

def difficulty_profile(difficulty: str) -> Dict[str, Any]:
    difficulty = (difficulty or "intermedia").strip().lower()
    profiles = {
        "básica": {
            "style": "comprensión directa, reconocimiento conceptual y relaciones simples",
            "temperature": 0.18,
        },
        "intermedia": {
            "style": "aplicación moderada, comparación entre conceptos y análisis de relaciones",
            "temperature": 0.24,
        },
        "avanzada": {
            "style": "inferencia, evaluación crítica, implicaciones y distinción entre matices conceptuales",
            "temperature": 0.30,
        },
    }
    return profiles.get(difficulty, profiles["intermedia"])


def build_questionnaire_prompt(context: str, n_questions: int, options_count: int, difficulty: str, instruction: str = "") -> Tuple[str, str]:
    profile = difficulty_profile(difficulty)
    instruction_block = f"\nInstrucción adicional del usuario: {clean_text(instruction)}\n" if instruction else ""
    system = (
        "Eres un generador académico de cuestionarios. Generas preguntas autónomas, claras y evaluables "
        "exclusivamente a partir del contexto proporcionado. No inventes información. No menciones páginas, "
        "tablas, figuras, fragmentos, chunks, contexto recuperado ni Orthogonal Attention. Devuelve únicamente JSON válido."
    )
    user = f"""Genera exactamente {n_questions} preguntas de opción múltiple en español.
{instruction_block}
Parámetros obligatorios:
- Dificultad: {difficulty}
- Estilo cognitivo: {profile['style']}
- Opciones por pregunta: {options_count}
- Una sola respuesta correcta por pregunta.

Reglas de calidad:
- Cada pregunta debe poder entenderse sin ver el documento original.
- Nombra el concepto, relación, proceso, hallazgo o criterio evaluado.
- No uses fórmulas genéricas como "qué idea resume mejor" o "según el recurso".
- Las opciones deben tener extensión y estilo comparables.
- Los distractores deben ser plausibles, pero conceptualmente incorrectos o incompletos.
- Alterna la posición de la respuesta correcta.

Devuelve solo JSON con esta estructura exacta:
{{
  "questions": [
    {{
      "question": "...",
      "difficulty": "{difficulty}",
      "cognitive_level": "comprensión / aplicación / análisis / evaluación / inferencia",
      "options": [
        {{"letter": "A", "text": "..."}},
        {{"letter": "B", "text": "..."}}
      ],
      "correct_letter": "A",
      "justification": "..."
    }}
  ]
}}

CONTEXTO:
{context}
"""
    return system, user


def build_flashcards_prompt(context: str, n_cards: int, difficulty: str, instruction: str = "") -> Tuple[str, str]:
    instruction_block = f"\nInstrucción adicional del usuario: {clean_text(instruction)}\n" if instruction else ""
    system = (
        "Eres un diseñador de flashcards educativas. Generas tarjetas autónomas, claras y variadas "
        "exclusivamente con base en el contexto. No menciones páginas, tablas, figuras, fragmentos, chunks, "
        "contexto recuperado ni Orthogonal Attention. Devuelve únicamente JSON válido."
    )
    user = f"""Genera exactamente {n_cards} flashcards en español.
{instruction_block}
Parámetros:
- Dificultad del lenguaje: {difficulty}

Reglas:
- El frente debe ser una pregunta específica sobre una idea central distinta.
- El reverso debe responder directamente con una explicación breve y completa.
- No repitas el mismo arranque de pregunta.
- El estudiante debe entender cada tarjeta sin consultar el documento original.

Devuelve solo JSON:
{{
  "cards": [
    {{"front": "...", "back": "..."}}
  ]
}}

CONTEXTO:
{context}
"""
    return system, user


# ============================================================
# Word / Excel
# ============================================================

def set_doc_styles(doc: Document) -> None:
    styles = doc.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(11)


def add_cover(doc: Document, title: str, subtitle: str = "") -> None:
    h = doc.add_heading(title, level=1)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if subtitle:
        p = doc.add_paragraph(subtitle)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(f"Generado: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    doc.add_paragraph("Sistema: Llama 4 + RAG con Orthogonal Attention aplicado a la selección de contexto.")
    doc.add_paragraph("")


def add_question_to_doc(doc: Document, q: Dict[str, Any], include_answer_key: bool) -> None:
    p = doc.add_paragraph()
    p.add_run(f"Pregunta {q['number']}. ").bold = True
    p.add_run(q["question"])
    for opt in q["options"]:
        doc.add_paragraph(f"{opt['letter']}) {opt['text']}")
    if include_answer_key:
        p = doc.add_paragraph()
        p.add_run("Respuesta correcta: ").bold = True
        p.add_run(q["correct_letter"])
        p = doc.add_paragraph()
        p.add_run("Justificación: ").bold = True
        p.add_run(q.get("justification", ""))
        if q.get("cognitive_level"):
            p = doc.add_paragraph()
            p.add_run("Nivel cognitivo: ").bold = True
            p.add_run(q.get("cognitive_level", ""))
    doc.add_paragraph("")


def create_question_docx(questions: List[Dict[str, Any]], include_answer_key: bool, output_path: Path) -> Path:
    doc = Document()
    set_doc_styles(doc)
    if include_answer_key:
        add_cover(doc, "Cuestionario · Versión profesor", "Incluye respuestas correctas y justificaciones")
    else:
        add_cover(doc, "Cuestionario · Versión estudiante", "No incluye respuestas correctas")
    for q in questions:
        add_question_to_doc(doc, q, include_answer_key=include_answer_key)
    doc.save(str(output_path))
    return output_path


def create_flashcards_docx(cards: List[Dict[str, Any]], output_path: Path) -> Path:
    doc = Document()
    set_doc_styles(doc)
    add_cover(doc, "Flashcards de estudio", "Tarjetas generadas desde el módulo de alumnado")
    table = doc.add_table(rows=1, cols=3)
    hdr = table.rows[0].cells
    hdr[0].text = "#"
    hdr[1].text = "Frente"
    hdr[2].text = "Reverso"
    for card in cards:
        row = table.add_row().cells
        row[0].text = str(card.get("number", ""))
        row[1].text = card.get("front", "")
        row[2].text = card.get("back", "")
    doc.save(str(output_path))
    return output_path


def build_questionnaire_zip(packet: Dict[str, Any]) -> Path:
    qid = packet["question_id"]
    out_dir = EXPORTS_DIR / qid
    out_dir.mkdir(parents=True, exist_ok=True)
    student_docx = out_dir / f"{qid}_cuestionario_estudiante.docx"
    teacher_docx = out_dir / f"{qid}_cuestionario_profesor.docx"
    create_question_docx(packet["questions"], include_answer_key=False, output_path=student_docx)
    create_question_docx(packet["questions"], include_answer_key=True, output_path=teacher_docx)
    zip_path = EXPORTS_DIR / f"{qid}_paquete_word.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(student_docx, arcname=student_docx.name)
        zf.write(teacher_docx, arcname=teacher_docx.name)
    return zip_path


def build_session_xlsx(session_data: Dict[str, Any]) -> Path:
    session_id = session_data["session_id"]
    output_path = EXPORTS_DIR / f"{session_id}_session_report.xlsx"
    if Workbook is None:
        output_path = EXPORTS_DIR / f"{session_id}_session_report.csv"
        rows = [["event_id", "type", "timestamp", "resource_id", "item_id", "details"]]
        for event in session_data.get("history", []):
            rows.append([event.get("event_id"), event.get("type"), event.get("timestamp"), event.get("resource_id"), event.get("item_id"), json.dumps(event, ensure_ascii=False)])
        output_path.write_text("\n".join(",".join(str(x).replace(",", ";") for x in row) for row in rows), encoding="utf-8")
        return output_path
    wb = Workbook()
    ws = wb.active
    ws.title = "Eventos"
    ws.append(["event_id", "type", "timestamp", "resource_id", "item_id", "details"])
    for event in session_data.get("history", []):
        ws.append([
            event.get("event_id"),
            event.get("type"),
            event.get("timestamp"),
            event.get("resource_id"),
            event.get("item_id"),
            json.dumps(event, ensure_ascii=False),
        ])
    ws2 = wb.create_sheet("Resumen")
    report = build_session_report(session_data)
    for key, value in report.get("aggregates", {}).items():
        ws2.append([key, value])
    wb.save(output_path)
    return output_path


# ============================================================
# Sesiones y reportes
# ============================================================

def load_session(session_id: str) -> Dict[str, Any]:
    path = session_path(session_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sesión no encontrada.")
    return json_read(path)


def save_session(session_data: Dict[str, Any]) -> None:
    json_write(session_path(session_data["session_id"]), session_data)


def append_session_event(session_id: str, event: Dict[str, Any]) -> None:
    if not session_id:
        return
    session_data = load_session(session_id)
    session_data.setdefault("history", [])
    event.setdefault("event_id", str(uuid.uuid4()))
    event.setdefault("timestamp", now_iso())
    session_data["history"].append(event)
    save_session(session_data)


def build_session_report(session_data: Dict[str, Any]) -> Dict[str, Any]:
    history = session_data.get("history", [])
    question_events = [h for h in history if h.get("type") == "questionnaire_generated"]
    flashcard_events = [h for h in history if h.get("type") == "flashcards_generated"]
    evaluation_events = [h for h in history if h.get("type") == "evaluation"]
    correct_values = [1.0 if h.get("is_correct") else 0.0 for h in evaluation_events if "is_correct" in h]
    session_id = session_data["session_id"]
    return {
        **session_data,
        "aggregates": {
            "n_events": len(history),
            "questionnaires_generated": len(question_events),
            "flashcard_sets_generated": len(flashcard_events),
            "evaluations": len(evaluation_events),
            "accuracy": float(np.mean(correct_values)) if correct_values else 0.0,
        },
        "review_count": len(list(REVIEWS_DIR.glob("*.json"))),
        "comparison_count": len([h for h in history if h.get("comparison_metrics")]),
    }


# ============================================================
# Endpoints
# ============================================================

@app.get("/")
def root():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=500, detail="No se encontró static/index.html.")
    return FileResponse(index_file)


@app.get("/health")
def health():
    return {"status": "healthy", "timestamp": now_iso()}


@app.get("/api/config")
def get_config():
    return {
        "space_mode": "docker_fastapi",
        "llm_provider": "huggingface_inference_client",
        "llm_model": HF_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "strict_llm_generation": STRICT_LLM_GENERATION,
        "oa_scope": "retrieval_reranking_before_generation",
        "llm_modified": False,
        "export_format": "docx_zip",
        "disclaimer": DISCLAIMER_TEXT,
        "consent_text": CONSENT_TEXT,
    }


@app.get("/api/resources")
def get_resources():
    items = []
    for path in sorted(RESOURCES_DIR.glob("*.json")):
        try:
            items.append(json_read(path))
        except Exception:
            continue
    return {"items": items}


@app.post("/api/resources/upload")
async def upload_resource(
    title: str = Form(...),
    license_name: str = Form("CC BY"),
    author: str = Form(""),
    file: UploadFile = File(...),
):
    if license_name not in ALLOWED_LICENSES:
        raise HTTPException(status_code=400, detail="Licencia no permitida.")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in {".pdf", ".txt", ".md", ".docx"}:
        raise HTTPException(status_code=400, detail="Formato no soportado. Usa PDF, DOCX, TXT o MD.")
    resource_id = f"rea_{uuid.uuid4().hex[:10]}"
    stored_path = RESOURCES_DIR / f"{resource_id}_{safe_filename(file.filename or 'resource') }"
    with stored_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    try:
        index_audit = build_index_for_resource(resource_id, stored_path)
    except Exception as exc:
        stored_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"No se pudo indexar el recurso: {exc}")
    meta = {
        "resource_id": resource_id,
        "title": clean_text(title),
        "license_name": license_name,
        "author": clean_text(author),
        "filename": file.filename,
        "file_path": str(stored_path),
        "created_at": now_iso(),
        "index_audit": index_audit,
    }
    json_write(resource_meta_path(resource_id), meta)
    return {"ok": True, "resource": meta}


@app.post("/api/session/start")
def start_session(payload: Dict[str, Any]):
    if not payload.get("consentimiento"):
        raise HTTPException(status_code=400, detail="Se requiere consentimiento informado.")
    role = payload.get("role", "student")
    if role not in {"student", "teacher"}:
        role = "student"
    session_id = f"ses_{uuid.uuid4().hex[:10]}"
    session_data = {
        "session_id": session_id,
        "user_id": clean_text(payload.get("user_id", "u_demo")),
        "role": role,
        "created_at": now_iso(),
        "profile": {
            "role": role,
            "modo_preferido": payload.get("modo_preferido", "mcq"),
            "idioma": payload.get("idioma", "es"),
            "presentation_mode": payload.get("presentation_mode", "web"),
        },
        "history": [],
    }
    save_session(session_data)
    json_write(consent_path(session_id), {"session_id": session_id, "consent_text": CONSENT_TEXT, "accepted_at": now_iso()})
    return {"session_id": session_id, "profile": session_data["profile"]}


@app.get("/api/session/report/{session_id}")
def get_session_report(session_id: str):
    return build_session_report(load_session(session_id))


@app.get("/api/export/session-xlsx/{session_id}")
def export_session_xlsx(session_id: str):
    path = build_session_xlsx(load_session(session_id))
    media_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" if path.suffix == ".xlsx" else "text/csv"
    return FileResponse(path, filename=path.name, media_type=media_type)


@app.post("/api/exam/question")
def generate_questionnaire(payload: Dict[str, Any]):
    resource_id = payload.get("resource_id", "")
    session_id = payload.get("session_id", "")
    if not resource_meta_path(resource_id).exists():
        raise HTTPException(status_code=404, detail="Recurso no encontrado.")
    session_data = load_session(session_id)
    if session_data.get("role") != "teacher":
        raise HTTPException(status_code=400, detail="La generación de cuestionarios está disponible para rol profesor.")

    n_questions = max(1, min(30, int(payload.get("n_questions", 5))))
    options_count = max(2, min(MAX_OPTIONS_PER_QUESTION, int(payload.get("options_count", 4))))
    difficulty = payload.get("difficulty", "intermedia")
    generation_instruction = ""
    query = (
        "Generar preguntas educativas claras, autónomas y semánticamente ricas "
        f"con {n_questions} preguntas, {options_count} opciones y dificultad {difficulty}."
    )
    selected_chunks, _, retrieval_metrics = retrieve_with_oa(resource_id, query)
    context = build_context(selected_chunks)
    system_prompt, user_prompt = build_questionnaire_prompt(context, n_questions, options_count, difficulty, generation_instruction)
    raw = call_llama4(system_prompt, user_prompt, max_tokens=3200, temperature=difficulty_profile(difficulty)["temperature"])
    questions = normalize_questions_payload(extract_json_from_text(raw), n_questions, options_count, difficulty)

    question_id = f"qpack_{uuid.uuid4().hex[:10]}"
    packet = {
        "question_id": question_id,
        "resource_id": resource_id,
        "session_id": session_id,
        "created_at": now_iso(),
        "difficulty": difficulty,
        "options_count": options_count,
        "n_questions": n_questions,
        "questions": questions,
        "comparison_metrics": retrieval_metrics.get("comparison_metrics", {}),
        "selected_metrics": retrieval_metrics.get("selected_metrics", {}),
        "orthogonal_attention_scope": retrieval_metrics.get("orthogonal_attention_scope"),
        "llm_model": HF_MODEL,
    }
    json_write(question_packet_path(question_id), packet)
    append_session_event(session_id, {
        "type": "questionnaire_generated",
        "resource_id": resource_id,
        "item_id": question_id,
        "question_count": n_questions,
        "comparison_metrics": packet["comparison_metrics"],
    })
    return {
        "question_id": question_id,
        "questions": questions,
        "debug": {
            "llm_model": HF_MODEL,
            "orthogonal_attention_applied": True,
            "orthogonal_attention_scope": packet["orthogonal_attention_scope"],
            "selected_metrics": packet["selected_metrics"],
            "comparison_metrics": packet["comparison_metrics"],
        },
    }


@app.get("/api/export/question-docx/{question_id}")
def export_question_docx(question_id: str):
    path = question_packet_path(question_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Cuestionario no encontrado.")
    zip_path = build_questionnaire_zip(json_read(path))
    return FileResponse(zip_path, filename=zip_path.name, media_type="application/zip")


# Alias para que no se rompa un HTML anterior que todavía apunte a PDF.
@app.get("/api/export/question-pdfs/{question_id}")
def export_question_docx_alias(question_id: str):
    return export_question_docx(question_id)


@app.post("/api/student/flashcards")
def generate_flashcards(payload: Dict[str, Any]):
    resource_id = payload.get("resource_id", "")
    session_id = payload.get("session_id", "")
    if not resource_meta_path(resource_id).exists():
        raise HTTPException(status_code=404, detail="Recurso no encontrado.")
    session_data = load_session(session_id)
    if session_data.get("role") != "student":
        raise HTTPException(status_code=400, detail="La generación de flashcards está disponible para rol alumno.")
    n_cards = max(3, min(20, int(payload.get("n_cards", 5))))
    difficulty = payload.get("difficulty", "intermedia")
    generation_instruction = ""
    query = f"Generar flashcards de estudio claras y variadas. Número de tarjetas: {n_cards}. Dificultad: {difficulty}."
    selected_chunks, _, retrieval_metrics = retrieve_with_oa(resource_id, query)
    context = build_context(selected_chunks)
    system_prompt, user_prompt = build_flashcards_prompt(context, n_cards, difficulty, generation_instruction)
    raw = call_llama4(system_prompt, user_prompt, max_tokens=2200, temperature=0.20)
    cards = normalize_flashcards_payload(extract_json_from_text(raw), n_cards)
    flashcards_id = f"fcards_{uuid.uuid4().hex[:10]}"
    packet = {
        "flashcards_id": flashcards_id,
        "resource_id": resource_id,
        "session_id": session_id,
        "created_at": now_iso(),
        "difficulty": difficulty,
        "cards": cards,
        "comparison_metrics": retrieval_metrics.get("comparison_metrics", {}),
        "selected_metrics": retrieval_metrics.get("selected_metrics", {}),
        "llm_model": HF_MODEL,
    }
    json_write(flashcards_packet_path(flashcards_id), packet)
    append_session_event(session_id, {
        "type": "flashcards_generated",
        "resource_id": resource_id,
        "item_id": flashcards_id,
        "cards_count": len(cards),
        "comparison_metrics": packet["comparison_metrics"],
    })
    return {
        "flashcards_id": flashcards_id,
        "cards": cards,
        "debug": {
            "llm_model": HF_MODEL,
            "orthogonal_attention_applied": True,
            "orthogonal_attention_scope": "retrieval_reranking_before_generation",
            "selected_metrics": packet["selected_metrics"],
            "comparison_metrics": packet["comparison_metrics"],
        },
    }


@app.get("/api/export/flashcards-docx/{flashcards_id}")
def export_flashcards_docx(flashcards_id: str):
    path = flashcards_packet_path(flashcards_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Flashcards no encontradas.")
    packet = json_read(path)
    output_path = EXPORTS_DIR / f"{flashcards_id}_flashcards.docx"
    create_flashcards_docx(packet["cards"], output_path)
    return FileResponse(output_path, filename=output_path.name, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")


@app.post("/api/exam/evaluate")
def evaluate_answer(payload: Dict[str, Any]):
    question_id = payload.get("question_id", "")
    user_answer = clean_text(payload.get("user_answer", ""))
    session_id = payload.get("session_id", "")
    path = question_packet_path(question_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Cuestionario no encontrado.")
    packet = json_read(path)
    expected = []
    for q in packet.get("questions", []):
        expected.append({"question": q["question"], "correct_letter": q["correct_letter"], "justification": q.get("justification", "")})
    result = {"feedback": "Respuesta registrada. Para evaluación formal, revise contra la versión docente del Word.", "expected": expected, "is_correct": None}
    if session_id:
        append_session_event(session_id, {"type": "evaluation", "item_id": question_id, "user_answer": user_answer, "is_correct": None})
    return result


@app.post("/api/exam/review")
def register_review(payload: Dict[str, Any]):
    question_id = payload.get("question_id", "")
    if not question_id:
        raise HTTPException(status_code=400, detail="question_id requerido.")
    review = {
        "question_id": question_id,
        "reviewer_name": clean_text(payload.get("reviewer_name", "")),
        "approved": bool(payload.get("approved", False)),
        "notes": clean_text(payload.get("notes", "")),
        "created_at": now_iso(),
    }
    json_write(review_path(question_id), review)
    return {"ok": True, "review": review}

