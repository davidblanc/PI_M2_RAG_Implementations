# PI-M2 — Sistema RAG para FAQ de HRCore

Chatbot de soporte inteligente para el equipo de atención al cliente de HRCore, una plataforma HR SaaS. El sistema responde preguntas frecuentes sobre políticas, funcionalidades y procedimientos consultando un documento FAQ interno, sin requerir búsquedas manuales ni intervención de agentes.

**Esto usa RAG (Retrieval-Augmented Generation)** porque primero recupera los fragmentos del documento más relevantes para la pregunta y luego los usa como contexto para que el LLM genere la respuesta. Esto permite que el modelo responda con información actualizada y específica del dominio sin necesidad de reentrenamiento, y hace el proceso auditable: cada respuesta incluye los chunks fuente que la respaldan.

---

## Estructura del proyecto

```
PI-M2/
├── data/
│   └── faq_document.txt      # Documento fuente (FAQ HRCore, ~2200 palabras)
├── outputs/
│   └── sample_queries.json   # Ejemplos de consulta–respuesta
├── src/
│   ├── build_index.py        # Pipeline de indexación → ChromaDB
│   ├── query.py              # Pipeline de consultas
│   ├── embeddings.py         # Abstracción de proveedores de embeddings
│   └── evaluator.py          # Agente evaluador de calidad RAG
├── .env.example              # Plantilla de variables de entorno
├── requirements.txt          # Dependencias con versiones fijas
├── pyproject.toml            # Configuración del proyecto (uv)
└── README.md
```

---

## Requisitos

- Python 3.11+
- Clave de API de OpenAI (para LLM; los embeddings pueden ser locales)

---

## Setup

### 1. Instalar dependencias

Con `pip`:
```bash
pip install -r requirements.txt
```

Con `uv` (recomendado):
```bash
uv sync
```

### 2. Configurar variables de entorno

```bash
cp .env.example .env
```

Edita `.env` con tu clave de OpenAI:

```
OPENAI_API_KEY=sk-...
EMBEDDING_PROVIDER=openai          # o "sentence-transformers" (local, sin costo)
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
ST_EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2
LLM_MODEL=gpt-4o-mini
```

---

## Uso

### Paso 1 — Construir el índice vectorial

Carga el documento FAQ, lo divide en chunks y genera embeddings. El índice se guarda en `data/index.json`.

```bash
python src/build_index.py
# o con uv:
uv run python src/build_index.py
```

Para usar embeddings **locales y gratuitos** (sentence-transformers):
```bash
EMBEDDING_PROVIDER=sentence-transformers python src/build_index.py
```

### Paso 2 — Consultar el sistema

```bash
python src/query.py --question "¿Cómo solicito vacaciones?"
```

Ejemplo de salida:
```json
{
  "user_question": "¿Cómo solicito vacaciones?",
  "system_answer": "Desde tu portal, accede al módulo 'Tiempo y Ausencias' y selecciona 'Solicitar vacaciones'...",
  "chunks_related": ["...", "...", "..."]
}
```

### Paso 3 (opcional) — Evaluar la calidad de la respuesta

```bash
python src/query.py --question "¿Cómo solicito vacaciones?" --evaluate
```

Agrega al JSON:
```json
{
  "evaluation": {
    "score": 9,
    "reason": "Puntaje 9/10: Los chunks recuperados son altamente relevantes y cubren directamente el proceso de solicitud de vacaciones. La respuesta es fiel al contexto sin alucinaciones. La completitud es alta, cubriendo el flujo completo de solicitud y aprobación."
  }
}
```

También puedes guardar resultados acumulativamente:
```bash
python src/query.py --question "Tu pregunta" --save --evaluate
```

---

## Decisiones técnicas

### ¿Por qué RAG?

Este sistema usa RAG porque separa el conocimiento (el documento FAQ) de la capacidad de razonamiento del LLM. En lugar de depender de lo que el modelo "recuerda" de su entrenamiento, primero recupera los fragmentos exactos del documento relevantes para la pregunta y luego los inyecta como contexto en el prompt. Esto garantiza que las respuestas sean precisas, atribuibles a fuentes concretas y fácilmente actualizables sin reentrenar el modelo.

### Estrategia de chunking: tamaño fijo con superposición

Se utiliza **chunking por tamaño fijo** con `chunk_size=400` caracteres y `overlap=50` caracteres.

**Justificación:** El documento FAQ contiene respuestas cortas y autocontenidas, lo que hace que un tamaño fijo sea adecuado y predecible. El overlap de 50 caracteres preserva el contexto entre chunks adyacentes, evitando que una respuesta quede cortada sin continuidad semántica.

### Vector store: ChromaDB con k-NN por similitud coseno

Los embeddings se persisten en **ChromaDB** (`data/chroma_db/`), una base de datos vectorial local. La búsqueda usa k-NN con métrica coseno sobre el índice HNSW interno de ChromaDB, recuperando los `k=5` chunks más similares.

**Justificación:** ChromaDB ofrece persistencia real en disco, una API simple y búsqueda vectorial eficiente sin necesidad de servidor externo. La similitud coseno es invariante a la magnitud de los vectores, lo que la hace robusta cuando la longitud de los chunks varía.

### Proveedor de embeddings configurable

El sistema soporta dos proveedores intercambiables mediante `EMBEDDING_PROVIDER`:
- `openai` — `text-embedding-3-small` (1536 dims, requiere API key)
- `sentence-transformers` — `paraphrase-multilingual-MiniLM-L12-v2` (384 dims, local, soporta español, sin costo)

---

## Dependencias principales

| Paquete | Versión | Uso |
|---------|---------|-----|
| `openai` | 2.24.0 | LLM y embeddings OpenAI |
| `chromadb` | — | Base de datos vectorial local |
| `numpy` | 2.4.2 | Operaciones vectoriales |
| `python-dotenv` | 1.2.2 | Carga de variables de entorno |
| `sentence-transformers` | 5.2.3 | Embeddings locales |
| `torch` | 2.10.0 | Backend de sentence-transformers |

Lista completa en `requirements.txt`.
