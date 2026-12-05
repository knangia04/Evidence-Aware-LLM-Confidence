
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


SEED = 42
ANALYSIS_DIR = Path("results") / f"benchmark_{SEED}" / "analysis"

METHODS = {
    "Nemotron Raw": "nemotron_raw",
    "Nemotron Calibrated": "nemotron_calibrated",
    "DeBERTa Raw": "deberta_raw",
    "Hybrid Calibrated": "hybrid_calibrated",
}


def load_predictions(path):
    with open(path, "r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def risk_coverage_curve(labels, scores):
    # Sort predictions from highest to lowest support confidence
    order = np.argsort(-scores, kind="stable")
    sorted_labels = labels[order]

    # Accept the top 1, 2, 3, ... N predictions
    accepted = np.arange(1, len(labels) + 1)

    # Count unsupported claims among accepted predictions
    unsupported = np.cumsum(1 - sorted_labels)

    # Coverage = fraction of all predictions accepted
    coverage = accepted / len(labels)

    # Risk = fraction of accepted predictions that are unsupported
    risk = unsupported / accepted

    return coverage, risk


def main():
    records = load_predictions(
        ANALYSIS_DIR / "predictions.csv"
    )

    labels = np.array([
        int(row["support_label"])
        for row in records
    ])

    plt.figure(figsize=(8, 5))

    for method_name, column in METHODS.items():
        scores = np.array([
            float(row[column])
            for row in records
        ])

        coverage, risk = risk_coverage_curve(labels, scores)

        # Area under the risk–coverage curve
        aurc = np.trapezoid(
            np.concatenate(([0.0], risk)),
            np.concatenate(([0.0], coverage)),
        )

        plt.plot(
            coverage,
            risk,
            label=f"{method_name} (AURC={aurc:.4f})",
        )

        print(f"{method_name}: AURC = {aurc:.4f}")

    plt.xlabel("Coverage (fraction of claims accepted)")
    plt.ylabel("Risk (fraction of accepted claims unsupported)")
    plt.title("Selective Answering: Risk–Coverage Curve")

    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    output_path = ANALYSIS_DIR / "risk_coverage.png"

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"\nSaved plot: {output_path}")


if __name__ == "__main__":
    main()
