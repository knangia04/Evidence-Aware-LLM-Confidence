
import json
from pathlib import Path

from models.llm import client, MODEL


INPUT_PATH = Path("results/scale_3_seed42_results.jsonl")
OUTPUT_PATH = Path("results/scale_3_seed42_contradictions.jsonl")


def generate_contradiction(evidence, claim):
    numbered_evidence = ""

    for index, sentence in enumerate(evidence):
        numbered_evidence += f"{index}: {sentence}\n"

    system_prompt = """
You are constructing synthetic evidence for an
NLP contradiction-detection experiment.

You will receive a claim and numbered evidence sentences.

Select one sentence whose modification can make the
evidence contradict the claim.

Rewrite only that sentence.

Requirements:
- Make the replacement explicitly contradict the claim.
- Preserve the original entities and topic.
- Change as few factual details as possible.
- Do not rewrite unrelated evidence.
- Return only valid JSON containing:
  - index: integer index of the sentence to replace
  - replacement: the rewritten sentence
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Claim:\n{claim}\n\n"
                    f"Evidence:\n{numbered_evidence}"
                )
            }
        ],
        temperature=0,
        max_tokens=8192
    )

    choice = response.choices[0]
    content = choice.message.content

    # print("Finish reason:", choice.finish_reason)
    print("Content:", repr(content))
    # print("Usage:", response.usage)

    if not content or not content.strip():
        raise ValueError(
            f"Empty model response. Finish reason: {choice.finish_reason}"
        )

    if not content:
        raise ValueError("Empty model response")

    result = json.loads(content)

    index = result["index"]
    replacement = result["replacement"]

    if not isinstance(index, int):
        raise ValueError("Invalid sentence index")

    if index < 0 or index >= len(evidence):
        raise ValueError("Sentence index out of range")

    if not isinstance(replacement, str) or not replacement.strip():
        raise ValueError("Invalid replacement sentence")

    if replacement.strip() == evidence[index].strip():
        raise ValueError("Evidence was not modified")

    contradictory_evidence = evidence.copy()
    contradictory_evidence[index] = replacement

    return {
        "index": index,
        "original_sentence": evidence[index],
        "replacement_sentence": replacement,
        "contradictory_evidence": contradictory_evidence
    }


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    completed = set()

    if OUTPUT_PATH.exists():
        with OUTPUT_PATH.open("r", encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                completed.add(record["question_id"])

    with (
        INPUT_PATH.open("r", encoding="utf-8") as input_file,
        OUTPUT_PATH.open("a", encoding="utf-8") as output_file
    ):
        for line in input_file:
            record = json.loads(line)

            if record["condition"] != "complete":
                continue

            question_id = record["question_id"]

            if question_id in completed:
                continue

            result = generate_contradiction(
                record["evidence"],
                record["verification_claim"]
            )

            output = {
                "question_id": question_id,
                "question": record["question"],
                "verification_claim": record["verification_claim"],
                "original_evidence": record["evidence"],
                "contradictory_evidence": result["contradictory_evidence"],
                "modified_index": result["index"],
                "original_sentence": result["original_sentence"],
                "replacement_sentence": result["replacement_sentence"],
                "validation_status": "pending"
            }

            output_file.write(
                json.dumps(output, ensure_ascii=False) + "\n"
            )
            output_file.flush()

            completed.add(question_id)

            print(f"\nQuestion: {record['question']}")
            print(f"Claim: {record['verification_claim']}")
            print(f"Original: {result['original_sentence']}")
            print(f"Modified: {result['replacement_sentence']}")

    print(f"\nSaved contradictions to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
