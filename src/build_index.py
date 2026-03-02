"""
Pipeline de indexación.

Pasos:
  1. Carga data/faq_document.txt
  2. Divide el texto en chunks con superposición (chunking por tamaño fijo)
  3. Genera embeddings para cada chunk según EMBEDDING_PROVIDER
  4. Guarda chunks + embeddings en data/index.json
"""

import json
from pathlib import Path

from dotenv import load_dotenv

from embeddings import get_embedder

load_dotenv()

DATA_DIR = Path(__file__).parent.parent / "data"
DOCUMENT_PATH = DATA_DIR / "faq_document.txt"
INDEX_PATH = DATA_DIR / "index.json"

# Parámetros de chunking
CHUNK_SIZE = 400   # caracteres por chunk
CHUNK_OVERLAP = 50  # caracteres de superposición entre chunks consecutivos


def load_document(path: Path) -> str:
    """Carga el documento fuente desde disco."""
    if not path.exists():
        raise FileNotFoundError(f"Documento no encontrado: {path}")
    return path.read_text(encoding="utf-8")


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Divide el texto en chunks de tamaño fijo con superposición.

    Estrategia elegida: chunking por tamaño fijo con overlap.
    - Simple y predecible: cada chunk tiene un tamaño máximo controlado.
    - El overlap preserva contexto entre chunks adyacentes, evitando
      que una idea quede cortada entre dos chunks sin relación.
    - Adecuado para documentos FAQ donde las respuestas son párrafos cortos.
    """
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def save_index(chunks: list[str], embeddings: list[list[float]], path: Path) -> None:
    """Persiste el índice (chunks + embeddings) en un archivo JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    index = {"chunks": chunks, "embeddings": embeddings}
    path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Índice guardado en: {path}")


def main() -> None:
    embed, provider_label = get_embedder()
    print(f"Proveedor de embeddings: {provider_label}")

    print(f"Cargando documento: {DOCUMENT_PATH}")
    text = load_document(DOCUMENT_PATH)
    print(f"  {len(text)} caracteres | ~{len(text.split())} palabras")

    chunks = chunk_text(text)
    print(f"Texto dividido en {len(chunks)} chunks (tamaño={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    print("Generando embeddings...")
    embeddings = embed(chunks)

    save_index(chunks, embeddings, INDEX_PATH)
    print(f"\nPipeline completado. {len(chunks)} chunks indexados.")


if __name__ == "__main__":
    main()
