
import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


SEED = 42
ANALYSIS_DIR = Path("results") / f"benchmark_{SEED}" / "analysis"


def load_csv(path):
    with open(path, "r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save_csv(path, records):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main():
    # 1. Load our question-grouped datasets
    train = load_csv(ANALYSIS_DIR / "train.csv")
    test = load_csv(ANALYSIS_DIR / "test.csv")

    y_train = np.array([
        int(row["support_label"]) for row in train
    ])

    # 2. Extract the two confidence signals
    train_nemotron = np.array([
        [float(row["nemotron_confidence"])] for row in train
    ])

    test_nemotron = np.array([
        [float(row["nemotron_confidence"])] for row in test
    ])

    train_hybrid = np.array([
        [
            float(row["nemotron_confidence"]),
            float(row["nli_entailment"]),
        ]
        for row in train
    ])

    test_hybrid = np.array([
        [
            float(row["nemotron_confidence"]),
            float(row["nli_entailment"]),
        ]
        for row in test
    ])

    # M1: Raw Nemotron confidence (no training)
    raw_nemotron = test_nemotron[:, 0]

    # M2: Calibrated Nemotron confidence
    nemotron_calibrator = LogisticRegression(
        random_state=SEED,
        max_iter=1000,
    )

    nemotron_calibrator.fit(train_nemotron, y_train)

    calibrated_nemotron = nemotron_calibrator.predict_proba(
        test_nemotron
    )[:, 1]

    # M3: Raw DeBERTa entailment (no training)
    raw_deberta = test_hybrid[:, 1]

    # M4: Hybrid logistic regression
    hybrid_calibrator = LogisticRegression(
        random_state=SEED,
        max_iter=1000,
    )

    hybrid_calibrator.fit(train_hybrid, y_train)

    calibrated_hybrid = hybrid_calibrator.predict_proba(
        test_hybrid
    )[:, 1]

    # 3. Save predictions for the held-out test set
    predictions = []

    for i, row in enumerate(test):
        predictions.append({
            "question_id": row["question_id"],
            "condition": row["condition"],
            "support_label": row["support_label"],
            "nemotron_raw": float(raw_nemotron[i]),
            "nemotron_calibrated": float(calibrated_nemotron[i]),
            "deberta_raw": float(raw_deberta[i]),
            "hybrid_calibrated": float(calibrated_hybrid[i]),
        })

    output_path = ANALYSIS_DIR / "predictions.csv"
    save_csv(output_path, predictions)

    print(f"Training records: {len(train)}")
    print(f"Testing records: {len(test)}")
    print("Methods: 4")
    print(f"Saved predictions: {output_path}")


if __name__ == "__main__":
    main()
