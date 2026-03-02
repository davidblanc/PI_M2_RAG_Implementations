# PI-M2 — Sistema RAG para FAQ de UniDigital

Pipeline de Recuperación-Augmentada-Generación (RAG) que responde preguntas sobre el documento de Preguntas Frecuentes de la plataforma UniDigital.

---

## Estructura del proyecto

```
PI-M2/
├── data/
│   ├── faq_document.txt      # Documento fuente (FAQ UniDigital)
│   └── index.json            # Índice generado (chunks + embeddings)
├── outputs/
│   └── sample_queries.json   # Ejemplos de consulta–respuesta
├── src/
│   ├── build_index.py        # Pipeline de indexación
│   └── query.py              # Pipeline de consultas
├── .env.example              # Plantilla de variables de entorno
├── pyproject.toml            # Dependencias del proyecto
└── README.md
```

---

## Requisitos

- Python 3.11+
- [`uv`](https://github.com/astral-sh/uv) como gestor de paquetes
- Clave de API de OpenAI

---

## Setup

### 1. Instalar dependencias

```bash
uv sync
```

### 2. Configurar variables de entorno

```bash
cp .env.example .env
```

Edita `.env` y reemplaza `your-key-here` con tu clave de OpenAI:

```
OPENAI_API_KEY=sk-...
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-4o-mini
```

---

## Uso

### Paso 1 — Construir el índice vectorial

Carga el documento FAQ, lo divide en chunks y genera embeddings. El índice se guarda en `data/index.json`.

```bash
uv run python src/build_index.py
```

Salida esperada:
```
Cargando documento: data/faq_document.txt
  8432 caracteres | ~1200 palabras
Texto dividido en 24 chunks (tamaño=400, overlap=50)
Generando embeddings con OpenAI...
  [1/24] Generando embedding...
  ...
Índice guardado en: data/index.json

Pipeline completado. 24 chunks indexados.
```

### Paso 2 — Consultar el sistema

```bash
uv run python src/query.py --question "¿Cómo me registro en UniDigital?"
```

Ejemplo de salida JSON:
```json
{
  "user_question": "¿Cómo me registro en UniDigital?",
  "system_answer": "Para registrarte, ingresa a portal.unidigital.edu...",
  "chunks_related": ["...", "...", "..."]
}
```

También puedes usarlo en modo interactivo:
```bash
uv run python src/query.py
```

Para guardar el resultado acumulativamente en `outputs/sample_queries.json`:
```bash
uv run python src/query.py --question "Tu pregunta" --save
```

---

## Decisiones técnicas

### Estrategia de chunking: tamaño fijo con superposición

Se utiliza **chunking por tamaño fijo** con `chunk_size=400` caracteres y `overlap=50` caracteres.

**Justificación:**
- El documento FAQ contiene respuestas cortas y autocontenidas, por lo que un tamaño fijo es adecuado.
- El overlap de 50 caracteres preserva el contexto entre chunks adyacentes, evitando que una respuesta quede cortada sin continuidad.
- Produce consistentemente 20+ chunks para el documento fuente, cumpliendo el requisito mínimo.
- Es simple, predecible y fácil de ajustar.

### Método de búsqueda vectorial: k-NN exacto por similitud coseno

Se implementa **búsqueda k-NN exacta** calculando la similitud coseno entre el embedding de la consulta y todos los embeddings del índice, recuperando los `k=5` más similares.

**Justificación:**
- Para un índice de 20–100 chunks, la búsqueda exacta es instantánea (< 1 ms) sin necesidad de índices aproximados (HNSW, IVF, etc.).
- La similitud coseno es invariante a la magnitud de los vectores, lo que la hace robusta cuando la longitud de los chunks varía.
- No requiere dependencias adicionales (se implementa con NumPy).

### Modelo de embeddings: `text-embedding-3-small`

Relación calidad/costo óptima para texto en español. Produce vectores de 1536 dimensiones.

### Modelo de generación: `gpt-4o-mini`

Suficientemente capaz para respuestas de soporte técnico, con latencia y costo reducidos respecto a modelos más grandes.

---

## Dependencias

| Paquete | Uso |
|---------|-----|
| `openai` | Embeddings y generación de respuestas |
| `numpy` | Cálculo de similitud coseno |
| `python-dotenv` | Carga de variables de entorno |
