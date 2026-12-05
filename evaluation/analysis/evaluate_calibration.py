
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss


SEED = 42
ANALYSIS_DIR = Path("results") / f"benchmark_{SEED}" / "analysis"

METHODS = {
    "Nemotron Raw": "nemotron_raw",
    "Nemotron Calibrated": "nemotron_calibrated",
    "DeBERTa Raw": "deberta_raw",
    "Hybrid Calibrated": "hybrid_calibrated",
}


def load_csv(path):
    with open(path, "r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def expected_calibration_error(y_true, probabilities, n_bins=10):
    """Calculate ECE using equal-width probability bins."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == n_bins - 1:
            mask = (probabilities >= lower) & (probabilities <= upper)
        else:
            mask = (probabilities >= lower) & (probabilities < upper)

        if not np.any(mask):
            continue

        average_confidence = probabilities[mask].mean()
        actual_support_rate = y_true[mask].mean()

        weight = mask.sum() / len(y_true)

        ece += weight * abs(
            average_confidence - actual_support_rate
        )

    return float(ece)


def risk_coverage_curve(y_true, probabilities):
    """
    Rank claims by predicted support probability.

    Coverage = fraction of claims accepted.
    Risk = fraction of accepted claims that are unsupported.
    """
    order = np.argsort(-probabilities, kind="stable")
    sorted_labels = y_true[order]

    accepted_counts = np.arange(1, len(y_true) + 1)

    unsupported_counts = np.cumsum(1 - sorted_labels)

    coverage = accepted_counts / len(y_true)
    risk = unsupported_counts / accepted_counts

    return coverage, risk


def calculate_aurc(y_true, probabilities):
    coverage, risk = risk_coverage_curve(y_true, probabilities)

    # Include the zero-coverage origin for integration.
    coverage = np.concatenate(([0.0], coverage))
    risk = np.concatenate(([0.0], risk))

    return float(np.trapezoid(risk, coverage))


def main():
    records = load_csv(ANALYSIS_DIR / "predictions.csv")

    y_true = np.array([
        int(row["support_label"]) for row in records
    ])

    if len(np.unique(y_true)) < 2:
        raise ValueError("AUROC requires both supported and unsupported labels.")

    results = []

    for method_name, column in METHODS.items():
        probabilities = np.array([
            float(row[column]) for row in records
        ])

        if not np.all(
            (probabilities >= 0) & (probabilities <= 1)
        ):
            raise ValueError(f"Invalid probabilities for {method_name}")

        results.append({
            "method": method_name,
            "auroc": roc_auc_score(y_true, probabilities),
            "brier": brier_score_loss(y_true, probabilities),
            "ece": expected_calibration_error(y_true, probabilities),
            "aurc": calculate_aurc(y_true, probabilities),
        })

    output_path = ANALYSIS_DIR / "metrics.csv"

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"Evaluated {len(records)} held-out records.\n")
    print(f"{'Method':<23} {'AUROC':>8} {'Brier':>8} {'ECE':>8} {'AURC':>8}")
    print("-" * 62)

    for result in results:
        print(
            f"{result['method']:<23} "
            f"{result['auroc']:>8.4f} "
            f"{result['brier']:>8.4f} "
            f"{result['ece']:>8.4f} "
            f"{result['aurc']:>8.4f}"
        )

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
