FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install .

FROM base AS dev
RUN pip install ".[dev]"
COPY tests/ tests/
CMD ["pytest", "-v"]

FROM base AS runtime
# Regenera las figuras y tablas de las tareas 1 a 4 y del caso A
CMD ["sh", "-c", "for t in tarea1 tarea2 tarea3 tarea4 tarea_a probar_coeficientes; do python -m psi_lab.lab1.tareas.$t || exit 1; done"]
