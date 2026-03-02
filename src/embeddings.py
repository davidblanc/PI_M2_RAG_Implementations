"""
Módulo de embeddings con soporte para múltiples proveedores.

Controlado por la variable de entorno EMBEDDING_PROVIDER:
  - "openai"               → API de OpenAI (requiere OPENAI_API_KEY)
  - "sentence-transformers" → modelo local descargado automáticamente (sin costo)

El modelo específico se controla con EMBEDDING_MODEL:
  - Para openai:               "text-embedding-3-small" (default)
  - Para sentence-transformers: "paraphrase-multilingual-MiniLM-L12-v2" (default)
    El modelo multilingual es adecuado para texto en español.
"""

import os
from typing import Callable

EmbedFn = Callable[[list[str]], list[list[float]]]


def _openai_embedder(model: str) -> EmbedFn:
    """Crea un embedder que llama a la API de OpenAI en batch."""
    from openai import OpenAI

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "EMBEDDING_PROVIDER=openai requiere configurar OPENAI_API_KEY."
        )
    client = OpenAI(api_key=api_key)

    def embed(texts: list[str]) -> list[list[float]]:
        # La API acepta listas: un solo request para todos los textos.
        response = client.embeddings.create(input=texts, model=model)
        # Los resultados vienen ordenados por índice, pero lo garantizamos explícitamente.
        items = sorted(response.data, key=lambda x: x.index)
        return [item.embedding for item in items]

    return embed


def _st_embedder(model: str) -> EmbedFn:
    """Crea un embedder local usando sentence-transformers (sin API key)."""
    from sentence_transformers import SentenceTransformer

    print(f"  Cargando modelo local: {model} ...")
    st_model = SentenceTransformer(model)

    def embed(texts: list[str]) -> list[list[float]]:
        vectors = st_model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        return vectors.tolist()

    return embed


def get_embedder() -> tuple[EmbedFn, str]:
    """
    Lee EMBEDDING_PROVIDER y EMBEDDING_MODEL del entorno y devuelve:
      - embed_fn: función (texts: list[str]) -> list[list[float]]
      - provider_label: string descriptivo para logs

    Uso:
        embed, label = get_embedder()
        vectors = embed(["texto 1", "texto 2"])
    """
    provider = os.getenv("EMBEDDING_PROVIDER", "openai").lower()

    if provider == "openai":
        model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        label = f"openai/{model}"
        return _openai_embedder(model), label

    if provider == "sentence-transformers":
        model = os.getenv("ST_EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
        label = f"sentence-transformers/{model}"
        return _st_embedder(model), label

    raise ValueError(
        f"EMBEDDING_PROVIDER desconocido: {provider!r}. "
        "Valores válidos: 'openai', 'sentence-transformers'."
    )
