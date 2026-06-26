from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
import uuid
import re


# ============================================================
# Capa compartida: tipos académicos reutilizables
# ============================================================

DifficultyLevel = str
CognitiveLevel = str


@dataclass
class LearningObjective:
    objective_id: str
    title: str
    description: str = ""


@dataclass
class LearningQuestion:
    question_id: str
    question: str
    options: List[Dict[str, str]]
    correct_letter: str
    explanation: str
    difficulty: DifficultyLevel = "intermedia"
    cognitive_level: CognitiveLevel = "comprensión"
    objective_id: str = "obj_general"
    topic: str = "Tema generado"
    subtopic: str = "Autoestudio"
    feedback: str = ""


@dataclass
class StudyActivity:
    activity_id: str
    activity_type: str
    visible_name: str
    description: str
    source_question_id: Optional[str] = None
    objective_id: Optional[str] = None
    payload: Optional[Dict[str, Any]] = None


ACTIVITY_CATALOG: Dict[str, Dict[str, str]] = {
    "flashcard_review": {
        "visible_name": "Repasar tarjetas",
        "description": "Estudia conceptos, preguntas o definiciones en formato de tarjeta.",
    },
    "retrieval_quiz": {
        "visible_name": "Practicar preguntas",
        "description": "Responde preguntas sin mirar la respuesta y recibe retroalimentación inmediata.",
    },
    "cloze_completion": {
        "visible_name": "Completar espacios",
        "description": "Completa palabras, conceptos o fragmentos faltantes.",
    },
    "self_explanation": {
        "visible_name": "Explicarlo con mis palabras",
        "description": "Explica un concepto o respuesta como si enseñaras a otra persona.",
    },
    "worked_example": {
        "visible_name": "Ver ejemplo guiado",
        "description": "Revisa una explicación paso a paso con una pregunta intermedia.",
    },
    "case_problem": {
        "visible_name": "Resolver caso aplicado",
        "description": "Aplica el tema en una situación breve.",
    },
    "error_diagnosis": {
        "visible_name": "Encuentra el error",
        "description": "Analiza una respuesta incorrecta y explica qué está mal.",
    },
    "micro_study_plan": {
        "visible_name": "Plan de estudio breve",
        "description": "Recibe una secuencia corta de estudio según tu avance.",
    },
}


ACTIVITY_CHOICES = [
    (meta["visible_name"], key) for key, meta in ACTIVITY_CATALOG.items()
]


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def get_option_text(question: Dict[str, Any], letter: str) -> str:
    letter = (letter or "").strip().upper()
    for option in question.get("options", []):
        if str(option.get("letter", "")).upper() == letter:
            return str(option.get("text", ""))
    return ""


def normalize_learning_question(raw: Dict[str, Any], index: int = 1, topic: str = "Tema generado") -> Dict[str, Any]:
    qid = raw.get("question_id") or f"q_{index:03d}"
    objective_id = raw.get("objective_id") or "obj_general"
    correct_letter = str(raw.get("correct_letter", "A")).upper().strip() or "A"
    explanation = str(raw.get("justification") or raw.get("explanation") or "").strip()
    if not explanation:
        explanation = "La respuesta correcta se deriva de la idea central evaluada por el reactivo."

    options = []
    for i, opt in enumerate(raw.get("options", [])):
        if isinstance(opt, dict):
            letter = str(opt.get("letter", chr(65 + i))).upper().strip()
            text = str(opt.get("text", "")).strip()
        else:
            letter = chr(65 + i)
            text = str(opt).strip()
        if text:
            options.append({"letter": letter, "text": text})

    return asdict(LearningQuestion(
        question_id=qid,
        question=str(raw.get("question", f"Pregunta {index}")).strip(),
        options=options,
        correct_letter=correct_letter,
        explanation=explanation,
        difficulty=str(raw.get("difficulty", "intermedia")),
        cognitive_level=str(raw.get("cognitive_level", "comprensión")),
        objective_id=objective_id,
        topic=str(raw.get("topic", topic)),
        subtopic=str(raw.get("subtopic", "Autoestudio")),
        feedback=str(raw.get("feedback", explanation)),
    ))


def build_learning_content_from_questions(
    questions: List[Dict[str, Any]],
    topic: str = "Cuestionario generado",
    difficulty: str = "intermedia",
    source_summary: str = "Contenido generado desde el módulo profesor",
) -> Dict[str, Any]:
    normalized_questions = [
        normalize_learning_question(q, index=i + 1, topic=topic)
        for i, q in enumerate(questions or [])
    ]

    objective = asdict(LearningObjective(
        objective_id="obj_general",
        title=f"Autoestudio: {topic}",
        description="Practicar, recuperar, explicar y aplicar los contenidos generados en el módulo profesor.",
    ))

    activities = []
    for question in normalized_questions:
        activities.extend(generate_activities_for_question(question))

    activities.append(asdict(StudyActivity(
        activity_id="activity_micro_plan_general",
        activity_type="micro_study_plan",
        visible_name=ACTIVITY_CATALOG["micro_study_plan"]["visible_name"],
        description=ACTIVITY_CATALOG["micro_study_plan"]["description"],
        source_question_id=None,
        objective_id="obj_general",
        payload={"topic": topic, "difficulty": difficulty},
    )))

    return {
        "content_id": f"learning_content_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "topic": topic,
        "difficulty": difficulty,
        "source_summary": source_summary,
        "objectives": [objective],
        "questions": normalized_questions,
        "activities": activities,
        "created_at": now_iso(),
    }


def generate_activities_for_question(question: Dict[str, Any]) -> List[Dict[str, Any]]:
    qid = question.get("question_id")
    objective_id = question.get("objective_id", "obj_general")
    activities = []

    for activity_type, meta in ACTIVITY_CATALOG.items():
        if activity_type == "micro_study_plan":
            continue
        activities.append(asdict(StudyActivity(
            activity_id=f"{activity_type}_{qid}",
            activity_type=activity_type,
            visible_name=meta["visible_name"],
            description=meta["description"],
            source_question_id=qid,
            objective_id=objective_id,
            payload=build_activity_payload(activity_type, question),
        )))

    return activities


def build_activity_payload(activity_type: str, question: Dict[str, Any]) -> Dict[str, Any]:
    correct_letter = question.get("correct_letter", "A")
    correct_text = get_option_text(question, correct_letter)
    explanation = question.get("explanation") or question.get("feedback") or ""
    incorrect_options = [
        opt for opt in question.get("options", [])
        if opt.get("letter") != correct_letter
    ]
    first_incorrect = incorrect_options[0] if incorrect_options else {"letter": "B", "text": "Una interpretación incompleta del contenido."}

    if activity_type == "flashcard_review":
        return {
            "front": question.get("question", ""),
            "back": f"Respuesta clave: {correct_text}\n\nExplicación: {explanation}",
        }

    if activity_type == "retrieval_quiz":
        return {
            "question": question.get("question", ""),
            "options": question.get("options", []),
            "correct_letter": correct_letter,
            "explanation": explanation,
        }

    if activity_type == "cloze_completion":
        cloze_text = correct_text or explanation or question.get("question", "")
        words = [w for w in re.findall(r"[A-Za-zÁÉÍÓÚáéíóúÑñÜü0-9]+", cloze_text) if len(w) > 4]
        target = words[0] if words else "concepto"
        prompt = re.sub(rf"\b{re.escape(target)}\b", "_____", cloze_text, count=1, flags=re.IGNORECASE)
        return {
            "prompt": prompt,
            "target": target,
            "hint": question.get("topic", "Revisa la idea central del reactivo."),
        }

    if activity_type == "self_explanation":
        return {
            "prompt": f"Explica con tus palabras por qué la respuesta correcta es: {correct_text}",
            "rubric": ["Claridad", "Uso de conceptos clave", "Ejemplo propio", "Dudas identificadas"],
        }

    if activity_type == "worked_example":
        return {
            "steps": [
                "1. Lee la pregunta e identifica la idea central.",
                f"2. Contrasta las opciones con la explicación disponible: {explanation}",
                f"3. Observa que la respuesta correcta es {correct_letter}: {correct_text}",
            ],
            "intermediate_question": "¿Cuál crees que sería el siguiente paso para justificar la respuesta?",
        }

    if activity_type == "case_problem":
        return {
            "case": (
                f"Situación aplicada: imagina que debes usar esta idea en una actividad académica o profesional. "
                f"Pregunta base: {question.get('question', '')}"
            ),
            "task": "Propón una decisión, acción o explicación breve usando el concepto central.",
            "expected_elements": [correct_text, explanation],
        }

    if activity_type == "error_diagnosis":
        return {
            "incorrect_answer": f"{first_incorrect.get('letter')}) {first_incorrect.get('text')}",
            "task": "Explica por qué esta respuesta es incorrecta o incompleta.",
            "correct_reference": f"{correct_letter}) {correct_text}",
            "explanation": explanation,
        }

    return {"prompt": question.get("question", "")}


def default_student_state(student_id: str = "student_demo") -> Dict[str, Any]:
    return {
        "studentId": student_id,
        "events": [],
        "review_schedule": {},
        "consecutive_correct": {},
        "recent_errors": [],
        "created_at": now_iso(),
    }


def get_due_review_count(student_state: Dict[str, Any]) -> int:
    schedule = (student_state or {}).get("review_schedule", {})
    now = datetime.now()
    due = 0
    for item in schedule.values():
        try:
            if datetime.fromisoformat(item.get("due_at")) <= now:
                due += 1
        except Exception:
            continue
    return due


def compute_mastery(student_state: Dict[str, Any]) -> float:
    events = (student_state or {}).get("events", [])
    scored = [e for e in events if e.get("isCorrect") is not None]
    if not scored:
        return 0.0
    return sum(1 for e in scored if e.get("isCorrect") is True) / max(1, len(scored))


def has_recent_errors(student_state: Dict[str, Any]) -> bool:
    return bool((student_state or {}).get("recent_errors", []))


def objective_requires_application(learning_content: Optional[Dict[str, Any]]) -> bool:
    if not learning_content:
        return False
    text = " ".join(q.get("cognitive_level", "") for q in learning_content.get("questions", []))
    text = text.lower()
    return any(term in text for term in ["aplic", "anal", "evalu", "infer"])


def recommend_activity(student_state: Dict[str, Any], learning_content: Optional[Dict[str, Any]]) -> Dict[str, str]:
    if not learning_content or not learning_content.get("questions"):
        return {
            "activity_type": "micro_study_plan",
            "visible_name": ACTIVITY_CATALOG["micro_study_plan"]["visible_name"],
            "reason": "No hay suficiente información generada todavía; conviene iniciar con un plan breve.",
        }

    due = get_due_review_count(student_state)
    mastery = compute_mastery(student_state)

    if due > 0:
        activity_type = "flashcard_review"
        reason = f"Tienes {due} ítem(s) pendientes de repaso."
    elif mastery < 0.40:
        activity_type = "worked_example"
        reason = "El dominio estimado es bajo; conviene revisar un ejemplo guiado."
    elif has_recent_errors(student_state):
        activity_type = "error_diagnosis"
        reason = "Hay errores recientes; conviene analizar qué salió mal."
    elif mastery < 0.75:
        activity_type = "retrieval_quiz"
        reason = "El dominio es medio; conviene practicar recuperación activa."
    elif objective_requires_application(learning_content):
        activity_type = "case_problem"
        reason = "El dominio es alto y el objetivo requiere aplicar o analizar."
    else:
        activity_type = "micro_study_plan"
        reason = "No hay señales suficientes; conviene seguir una secuencia breve."

    return {
        "activity_type": activity_type,
        "visible_name": ACTIVITY_CATALOG[activity_type]["visible_name"],
        "reason": reason,
    }


def schedule_next_review(success: bool, consecutive_correct: int) -> Tuple[str, int]:
    if not success:
        delta = timedelta(hours=6)
        new_streak = 0
    else:
        new_streak = consecutive_correct + 1
        if new_streak == 1:
            delta = timedelta(days=1)
        elif new_streak == 2:
            delta = timedelta(days=3)
        elif new_streak == 3:
            delta = timedelta(days=7)
        elif new_streak == 4:
            delta = timedelta(days=14)
        else:
            delta = timedelta(days=30)
    return (datetime.now() + delta).isoformat(timespec="seconds"), new_streak


def record_study_event(
    student_state: Dict[str, Any],
    activity_id: str,
    activity_type: str,
    source_question_id: Optional[str],
    objective_id: Optional[str],
    student_answer: str,
    is_correct: Optional[bool],
    confidence: int,
    response_time_seconds: int = 0,
) -> Dict[str, Any]:
    state = dict(student_state or default_student_state())
    state.setdefault("events", [])
    state.setdefault("review_schedule", {})
    state.setdefault("consecutive_correct", {})
    state.setdefault("recent_errors", [])

    event = {
        "eventId": str(uuid.uuid4()),
        "studentId": state.get("studentId", "student_demo"),
        "activityId": activity_id,
        "activityType": activity_type,
        "sourceQuestionId": source_question_id,
        "objectiveId": objective_id,
        "studentAnswer": student_answer,
        "isCorrect": is_correct,
        "confidence": int(confidence or 0),
        "responseTimeSeconds": int(response_time_seconds or 0),
        "createdAt": now_iso(),
    }
    state["events"] = state["events"] + [event]

    if activity_type in {"flashcard_review", "retrieval_quiz"} and source_question_id:
        previous_streak = int(state["consecutive_correct"].get(source_question_id, 0))
        due_at, new_streak = schedule_next_review(bool(is_correct), previous_streak)
        state["consecutive_correct"][source_question_id] = new_streak
        state["review_schedule"][source_question_id] = {
            "due_at": due_at,
            "consecutive_correct": new_streak,
            "last_result": is_correct,
        }

    if is_correct is False and source_question_id:
        recent = [source_question_id] + [x for x in state.get("recent_errors", []) if x != source_question_id]
        state["recent_errors"] = recent[:10]

    return state


def build_mock_learning_content() -> Dict[str, Any]:
    mock_questions = [
        {
            "question": "¿Cuál es el propósito principal de usar recuperación aumentada en un sistema educativo con IA?",
            "options": [
                {"letter": "A", "text": "Aportar contexto verificable antes de generar una respuesta."},
                {"letter": "B", "text": "Sustituir por completo la evaluación docente."},
                {"letter": "C", "text": "Eliminar la necesidad de diseñar objetivos de aprendizaje."},
                {"letter": "D", "text": "Reducir toda explicación a una respuesta automática."},
            ],
            "correct_letter": "A",
            "justification": "La recuperación aumentada incorpora información relevante del corpus para fundamentar la generación.",
            "difficulty": "intermedia",
            "cognitive_level": "aplicación",
        },
        {
            "question": "¿Qué ventaja tiene convertir un cuestionario docente en actividades de autoestudio?",
            "options": [
                {"letter": "A", "text": "Permite reutilizar reactivos como práctica, repaso y retroalimentación."},
                {"letter": "B", "text": "Impide que el estudiante revise sus errores."},
                {"letter": "C", "text": "Hace innecesario registrar el avance del estudiante."},
                {"letter": "D", "text": "Convierte todas las preguntas en definiciones aisladas."},
            ],
            "correct_letter": "A",
            "justification": "La misma información académica puede transformarse en varias actividades sin duplicar lógica.",
            "difficulty": "intermedia",
            "cognitive_level": "análisis",
        },
    ]
    return build_learning_content_from_questions(mock_questions, topic="Demo de autoestudio", difficulty="intermedia")


def summarize_progress(student_state: Dict[str, Any]) -> Dict[str, Any]:
    events = (student_state or {}).get("events", [])
    mastery = compute_mastery(student_state)
    due = get_due_review_count(student_state)
    correct = sum(1 for e in events if e.get("isCorrect") is True)
    incorrect = sum(1 for e in events if e.get("isCorrect") is False)
    return {
        "events_count": len(events),
        "correct": correct,
        "incorrect": incorrect,
        "mastery": mastery,
        "due_reviews": due,
        "recent_errors": len((student_state or {}).get("recent_errors", [])),
    }
