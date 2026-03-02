"""
Agente evaluador de respuestas RAG.

Recibe el resultado completo del pipeline de consulta y devuelve una
puntuación de calidad evaluando tres dimensiones:

  1. Relevancia de chunks: ¿los chunks recuperados responden la pregunta?
  2. Fidelidad:           ¿la respuesta se basa en los chunks sin alucinar?
  3. Completitud:         ¿la respuesta cubre completamente lo que se preguntó?

Salida:
  {
    "score":  <int 0-10>,
    "reason": <str con ≥50 caracteres justificando el puntaje>
  }
"""

import json
import os

from openai import OpenAI

EVALUATOR_SYSTEM_PROMPT = """\
Eres un evaluador experto de sistemas RAG (Retrieval-Augmented Generation).
Tu tarea es analizar la calidad de una respuesta generada por un chatbot de soporte.

Evalúa las siguientes dimensiones y asigna un puntaje global de 0 a 10:

1. **Relevancia de chunks** (0-10): ¿Los fragmentos recuperados contienen información
   pertinente para responder la pregunta? ¿Son los correctos?

2. **Fidelidad de la respuesta** (0-10): ¿La respuesta se basa en los chunks
   proporcionados sin inventar información que no está en ellos?

3. **Completitud** (0-10): ¿La respuesta cubre todos los aspectos de la pregunta
   o deja puntos importantes sin responder?

El puntaje final es el promedio ponderado de estas tres dimensiones.

Responde ÚNICAMENTE con un objeto JSON válido con exactamente estas dos claves:
- "score": entero entre 0 y 10 (promedio redondeado)
- "reason": string de al menos 50 caracteres explicando el puntaje, mencionando
  las tres dimensiones evaluadas y señalando fortalezas y debilidades concretas.

Ejemplo de formato esperado:
{"score": 8, "reason": "Puntaje 8/10: Los chunks son altamente relevantes y cubren la pregunta directamente. La respuesta es fiel al contexto sin alucinaciones. Sin embargo, podría incorporar más detalle del tercer chunk sobre el proceso de activación."}
"""


def evaluate(
    user_question: str,
    system_answer: str,
    chunks_related: list[str],
    client: OpenAI,
    model: str = "gpt-4o-mini",
) -> dict:
    """
    Evalúa la calidad de una respuesta RAG.

    Returns:
        {"score": int, "reason": str}
    """
    chunks_text = "\n\n".join(
        f"[Chunk {i + 1}]:\n{chunk}" for i, chunk in enumerate(chunks_related)
    )

    user_message = f"""\
Pregunta del usuario:
{user_question}

Respuesta generada por el sistema:
{system_answer}

Chunks recuperados como contexto:
{chunks_text}
"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content.strip()
    result = json.loads(raw)

    # Validaciones mínimas
    score = int(result.get("score", 0))
    reason = str(result.get("reason", ""))

    if not (0 <= score <= 10):
        raise ValueError(f"Score fuera de rango: {score}")
    if len(reason) < 50:
        raise ValueError(f"Reason demasiado corto ({len(reason)} chars): {reason!r}")

    return {"score": score, "reason": reason}


def evaluate_from_result(result: dict, client: OpenAI, model: str = "gpt-4o-mini") -> dict:
    """Wrapper que acepta directamente el dict de salida del pipeline de consultas."""
    return evaluate(
        user_question=result["user_question"],
        system_answer=result["system_answer"],
        chunks_related=result["chunks_related"],
        client=client,
        model=model,
    )


def main() -> None:
    """Evalúa un resultado RAG leído desde stdin (JSON)."""
    import sys

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY no configurada.")

    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    client = OpenAI(api_key=api_key)

    raw = sys.stdin.read().strip()
    if not raw:
        print("Error: pasa el JSON del resultado RAG por stdin.", file=sys.stderr)
        sys.exit(1)

    rag_result = json.loads(raw)
    evaluation = evaluate_from_result(rag_result, client, model)

    print(json.dumps(evaluation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
