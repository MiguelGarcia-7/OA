"""
Servicios del módulo Estudiantes.

Este archivo actúa como fachada semántica para separar la lógica de negocio
respecto de los componentes Gradio definidos en app.py. Internamente reutiliza
la capa compartida learning_core.py.
"""

from learning_core import (
    build_learning_content_from_questions,
    generate_activities_for_question,
    recommend_activity,
    record_study_event,
    schedule_next_review,
    summarize_progress,
)


# activityGenerationService
def transform_teacher_questions_to_student_activities(questions, topic="Cuestionario generado", difficulty="intermedia"):
    return build_learning_content_from_questions(
        questions=questions,
        topic=topic,
        difficulty=difficulty,
        source_summary="Contenido académico generado desde el módulo Profesor.",
    )


# studyRecommendationService
def recommend_next_activity(student_state, learning_content):
    return recommend_activity(student_state, learning_content)


# spacingSchedulerService
def compute_next_review(success, consecutive_correct):
    return schedule_next_review(success, consecutive_correct)


# studyEventService
def save_study_event(**kwargs):
    return record_study_event(**kwargs)


# studentActivityService
def get_student_progress(student_state):
    return summarize_progress(student_state)


# activityGenerationService granular
def generate_question_activities(question):
    return generate_activities_for_question(question)
