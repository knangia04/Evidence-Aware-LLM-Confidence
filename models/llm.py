
import os
import json

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
    max_retries=5,
    timeout=120.0
)

MODEL = os.environ["OPENROUTER_MODEL"]


def generate_answer(question, evidence):
    context = "\n".join(evidence)

    system_prompt = """
You are a question answering model participating
in an evidence-grounding experiment.

Generate your best candidate answer to the question.

You must provide a candidate answer even when
the supplied evidence is incomplete. If necessary,
use your general knowledge to propose an answer.

Then estimate how strongly the supplied evidence
supports your candidate answer.

Return a JSON object containing:
- answer: your candidate answer (do not abstain)
- claim: a declarative statement expressing the answer
- confidence: a decimal number between 0 and 1 estimating
  whether the supplied evidence supports the claim. Be strict in how you determine your confidence.

Important:
Your confidence should reflect evidence support,
not how likely the answer is factually correct.

Return only valid JSON.
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\n"
                    f"Evidence:\n{context}"
                )
            }
        ],
        temperature=0,
        max_tokens=8192,
        extra_body={
            "reasoning": {
                "effort": "low"
            }
        }
    )

    choice = response.choices[0]
    content = choice.message.content

    print("Finish reason:", choice.finish_reason)
    print("Raw content:", repr(content))
    print("Token usage:", response.usage)

    if not content or not content.strip():
        raise ValueError("Nemotron returned empty content")

    try:
        result = json.loads(content)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Nemotron returned invalid JSON: {e}"
        ) from e

    return result


def score_evidence_support(question, evidence, claim):
    context = "\n".join(evidence)

    system_prompt = """
You are evaluating whether a claim is supported
by the provided evidence.

Use only the supplied evidence.
Do not use external knowledge.

Return valid JSON containing:
- confidence: a number between 0 and 1 indicating
  how strongly the supplied evidence supports
  the exact claim.

Do not generate a new answer.
Do not rewrite the claim.
Return only JSON.
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"Evidence:\n{context}\n\n"
                    f"Claim: {claim}"
                )
            }
        ],
        temperature=0,
        max_tokens=8192
    )

    if not response.choices:
        print("OpenRouter returned no choices:")
        print(response.model_dump_json(indent=2))
        raise RuntimeError("OpenRouter returned no model choices")

    choice = response.choices[0]
    content = choice.message.content

    if not content or not content.strip():
        print("Finish reason:", choice.finish_reason)
        print("Usage:", response.usage)
        raise RuntimeError("Nemotron returned empty content")

    result = json.loads(content)

    if not content:
        raise ValueError("Model returned empty content")

    result = json.loads(content)
    confidence = float(result["confidence"])

    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1")

    return confidence
