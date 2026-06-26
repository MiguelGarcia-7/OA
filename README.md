---
title: OA
emoji: 🧠
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# OA

Space Docker para el sistema de evaluación inteligente con OA/NAOA, aprendizaje adaptativo básico y generación/evaluación de preguntas sobre REA.

## Qué incluye
- Carga de REA (`pdf`, `txt`, `md`)
- Indexación semántica con embeddings
- Comparación interna `baseline` vs `NAOA`
- Sesión adaptativa con perfil inicial
- Modo opción múltiple y modo respuesta abierta
- Revisión docente
- Reporte de sesión
- Interfaz web simple servida por FastAPI

## Archivos principales
- `backend_main.py`
- `requirements.txt`
- `Dockerfile`
- `static/index.html`
