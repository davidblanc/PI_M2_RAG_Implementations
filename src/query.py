"""
Pipeline de consultas.

Pasos:
  1. Recibe la pregunta del usuario (--question o stdin)
  2. Carga el índice persistido en data/index.json
  3. Convierte la pregunta a embedding según EMBEDDING_PROVIDER
  4. Realiza búsqueda k-NN por similitud coseno sobre los embeddings del índice
  5. Recupera los k chunks más relevantes
  6. Genera una respuesta con un LLM (gpt-4o-mini) usando los chunks como contexto
  7. Imprime en stdout JSON con: user_question, system_answer, chunks_related

Nota: el LLM de generación siempre usa OpenAI (OPENAI_API_KEY requerida).
      Para los embeddings, usa EMBEDDING_PROVIDER (openai | sentence-transformers).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from embeddings import get_embedder
from evaluator import evaluate_from_result

load_dotenv()

DATA_DIR = Path(__file__).parent.parent / "data"
INDEX_PATH = DATA_DIR / "index.json"
OUTPUTS_DIR = Path(__file__).parent.parent / "outputs"

TOP_K = 5  # número de chunks recuperados por consulta

SYSTEM_PROMPT = (
    "Eres un asistente de soporte para la plataforma UniDigital. "
    "Responde de forma clara y concisa usando únicamente la información "
    "del contexto proporcionado. Si la respuesta no se encuentra en el "
    "contexto, indícalo explícitamente."
)


def load_index(path: Path) -> tuple[list[str], np.ndarray]:
    """Carga el índice desde disco y devuelve chunks y matriz de embeddings."""
    if not path.exists():
        raise FileNotFoundError(
            f"Índice no encontrado: {path}\n"
            "Ejecuta primero: uv run python src/build_index.py"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    chunks: list[str] = data["chunks"]
    embeddings = np.array(data["embeddings"], dtype=np.float32)
    return chunks, embeddings


def cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """
    Calcula la similitud coseno entre query_vec y cada fila de matrix.

    Método de búsqueda elegido: k-NN exacto por similitud coseno.
    - Para el tamaño de este índice (20-100 chunks) la búsqueda exacta
      es instantánea; no se justifica el overhead de índices ANN (HNSW, etc.).
    - La similitud coseno es invariante a la magnitud del vector, lo que
      la hace robusta cuando el largo de los chunks varía.
    """
    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    matrix_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
    return matrix_norm @ query_norm


def retrieve_top_k(
    query_vec: np.ndarray,
    chunks: list[str],
    embeddings: np.ndarray,
    k: int = TOP_K,
) -> list[str]:
    """Devuelve los k chunks con mayor similitud coseno a la consulta."""
    scores = cosine_similarity(query_vec, embeddings)
    top_indices = np.argsort(scores)[::-1][:k]
    return [chunks[i] for i in top_indices]


def generate_answer(
    question: str,
    context_chunks: list[str],
    client: OpenAI,
    model: str,
) -> str:
    """Genera una respuesta usando el LLM con los chunks como contexto."""
    context = "\n\n---\n\n".join(context_chunks)
    user_message = f"Contexto:\n{context}\n\nPregunta: {question}"

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def run_query(question: str, embed, llm_client: OpenAI, llm_model: str) -> dict:
    """Ejecuta el pipeline completo y devuelve el dict de resultado."""
    chunks, embeddings = load_index(INDEX_PATH)

    query_vec = np.array(embed([question])[0], dtype=np.float32)
    related_chunks = retrieve_top_k(query_vec, chunks, embeddings)
    answer = generate_answer(question, related_chunks, llm_client, llm_model)

    return {
        "user_question": question,
        "system_answer": answer,
        "chunks_related": related_chunks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Consulta el sistema RAG de UniDigital.")
    parser.add_argument("--question", "-q", type=str, help="Pregunta a realizar al sistema.")
    parser.add_argument(
        "--save",
        action="store_true",
        help="Guarda el resultado en outputs/sample_queries.json (modo acumulativo).",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Ejecuta el agente evaluador y agrega 'evaluation' al JSON de salida.",
    )
    args = parser.parse_args()

    # El LLM de generación siempre requiere OpenAI
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("Variable de entorno OPENAI_API_KEY no configurada (requerida para el LLM).")

    llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_client = OpenAI(api_key=api_key)

    embed, provider_label = get_embedder()
    print(f"Proveedor de embeddings: {provider_label}", file=sys.stderr)

    if args.question:
        question = args.question
    else:
        question = input("Ingresa tu pregunta: ").strip()
        if not question:
            print("Error: la pregunta no puede estar vacía.", file=sys.stderr)
            sys.exit(1)

    print(f"Procesando: {question!r}", file=sys.stderr)
    result = run_query(question, embed, llm_client, llm_model)

    if args.evaluate:
        print("Evaluando respuesta...", file=sys.stderr)
        result["evaluation"] = evaluate_from_result(result, llm_client, llm_model)

    output_json = json.dumps(result, ensure_ascii=False, indent=2)
    print(output_json)

    if args.save:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        sample_path = OUTPUTS_DIR / "sample_queries.json"

        existing: list[dict] = []
        if sample_path.exists():
            existing = json.loads(sample_path.read_text(encoding="utf-8"))

        existing.append(result)
        sample_path.write_text(
            json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Resultado guardado en: {sample_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
