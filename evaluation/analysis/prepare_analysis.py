
import csv
import json
from pathlib import Path

SEED = 42
RESULTS_DIR = Path("results") / f"benchmark_{SEED}"


def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def load_support_labels(path):
    labels = {}

    with open(path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            key = (row["question_id"], row["condition"])
            labels[key] = int(row["support_label"])

    return labels


def main():
    # 1. Load benchmark results
    base = load_jsonl(RESULTS_DIR / "base_scores.jsonl")
    contradictions = load_jsonl(
        RESULTS_DIR / "contradiction_scores.jsonl"
    )

    print(f"Base records: {len(base)}")
    print(f"Contradiction records: {len(contradictions)}")

    all_records = base + contradictions

    # 2. Load human/AI-assisted reference annotations
    labels = load_support_labels(
        RESULTS_DIR / "support_review.csv"
    )

    # 3. Standardize records into a common format
    prepared = []

    for record in all_records:
        question_id = record["question_id"]
        condition = record["condition"]

        if condition == "contradictory":
            support_label = int(record["support_label"])
        else:
            support_label = labels[(question_id, condition)]

        prepared.append({
            "question_id": question_id,
            "condition": condition,
            "verification_claim": record["verification_claim"],
            "nemotron_confidence": float(
                record["self_confidence"]
            ),
            "nli_entailment": float(
                record["nli_scores"]["entailment"]
            ),
            "support_label": support_label,
        })

    # 4. Summarize the dataset
    supported = sum(r["support_label"] for r in prepared)
    unsupported = len(prepared) - supported

    print(f"Total records: {len(prepared)}")
    print(f"Supported: {supported}")
    print(f"Unsupported: {unsupported}")

    # 5. Save combined dataset
    output_dir = RESULTS_DIR / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "prepared.csv"

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "question_id",
                "condition",
                "verification_claim",
                "nemotron_confidence",
                "nli_entailment",
                "support_label",
            ],
        )

        writer.writeheader()
        writer.writerows(prepared)

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
