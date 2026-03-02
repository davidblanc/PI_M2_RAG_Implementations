"""
Pipeline de indexación.

Pasos:
  1. Carga data/faq_document.txt
  2. Divide el texto en chunks con superposición (chunking por tamaño fijo)
  3. Genera embeddings para cada chunk según EMBEDDING_PROVIDER
  4. Persiste chunks + embeddings en ChromaDB (data/chroma_db/)
"""

from pathlib import Path

import chromadb
from dotenv import load_dotenv

from embeddings import get_embedder

load_dotenv()

DATA_DIR = Path(__file__).parent.parent / "data"
DOCUMENT_PATH = DATA_DIR / "faq_document.txt"
CHROMA_DIR = DATA_DIR / "chroma_db"
COLLECTION_NAME = "faq_chunks"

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


def save_to_chroma(
    chunks: list[str],
    embeddings: list[list[float]],
    chroma_dir: Path,
    collection_name: str = COLLECTION_NAME,
) -> None:
    """
    Persiste chunks y embeddings en una colección ChromaDB local.

    Usa métrica coseno para la búsqueda vectorial.
    Si la colección ya existe, la elimina y la recrea (re-indexación limpia).
    """
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))

    # Re-indexación limpia
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(collection_name)

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},  # similitud coseno
    )

    ids = [f"chunk_{i}" for i in range(len(chunks))]
    collection.add(ids=ids, documents=chunks, embeddings=embeddings)
    print(f"Colección '{collection_name}' guardada en: {chroma_dir}")
    print(f"  {collection.count()} documentos indexados.")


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

    save_to_chroma(chunks, embeddings, CHROMA_DIR)
    print(f"\nPipeline completado. {len(chunks)} chunks indexados en ChromaDB.")


if __name__ == "__main__":
    main()
