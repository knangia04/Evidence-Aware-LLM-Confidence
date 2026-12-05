
import csv
from pathlib import Path

import numpy as np


SEED = 42
ANALYSIS_DIR = Path("results") / f"benchmark_{SEED}" / "analysis"


def load_csv(path):
    with open(path, "r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def analyze_pairs(records, target_condition, require_support_loss=False):
    # Organize records by question ID and evidence condition
    grouped = {}

    for row in records:
        question_id = row["question_id"]
        condition = row["condition"]

        grouped.setdefault(question_id, {})[condition] = row

    nemotron_drops = []
    deberta_drops = []

    for question_id, conditions in grouped.items():
        if "complete" not in conditions:
            continue

        if target_condition not in conditions:
            continue

        complete = conditions["complete"]
        modified = conditions[target_condition]

        # For the support-loss analysis, only include genuine
        # supported -> unsupported transitions.
        if require_support_loss:
            if int(complete["support_label"]) != 1:
                continue

            if int(modified["support_label"]) != 0:
                continue

        nemotron_drop = (
            float(complete["nemotron_confidence"])
            - float(modified["nemotron_confidence"])
        )

        deberta_drop = (
            float(complete["nli_entailment"])
            - float(modified["nli_entailment"])
        )

        nemotron_drops.append(nemotron_drop)
        deberta_drops.append(deberta_drop)

    if not nemotron_drops:
        print("No eligible pairs found.")
        return

    nemotron_drops = np.array(nemotron_drops)
    deberta_drops = np.array(deberta_drops)

    print(f"Paired questions: {len(nemotron_drops)}")

    print(
        f"Nemotron mean confidence drop: "
        f"{nemotron_drops.mean():.4f}"
    )

    print(
        f"DeBERTa mean entailment drop: "
        f"{deberta_drops.mean():.4f}"
    )

    print(
        f"Nemotron decreased in "
        f"{np.mean(nemotron_drops > 0) * 100:.1f}% of pairs"
    )

    print(
        f"DeBERTa decreased in "
        f"{np.mean(deberta_drops > 0) * 100:.1f}% of pairs"
    )


def main():
    records = load_csv(ANALYSIS_DIR / "prepared.csv")

    print("=== COMPLETE VS MISSING: ALL PAIRS ===")
    analyze_pairs(records, "missing")

    print("\n=== COMPLETE VS MISSING: SUPPORT LOST ===")
    analyze_pairs(
        records,
        "missing",
        require_support_loss=True,
    )

    print("\n=== COMPLETE VS CONTRADICTORY ===")
    analyze_pairs(
        records,
        "contradictory",
        require_support_loss=True,
    )


if __name__ == "__main__":
    main()
