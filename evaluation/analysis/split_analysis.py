
import csv
from pathlib import Path

from sklearn.model_selection import train_test_split


SEED = 42
RESULTS_DIR = Path("results") / f"benchmark_{SEED}"
ANALYSIS_DIR = RESULTS_DIR / "analysis"


def load_csv(path):
    with open(path, "r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save_csv(path, records):
    if not records:
        raise ValueError("Cannot save an empty dataset.")

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main():
    # 1. Load the prepared benchmark
    records = load_csv(ANALYSIS_DIR / "prepared.csv")

    # 2. Extract unique question IDs
    question_ids = sorted({
        record["question_id"]
        for record in records
    })

    # 3. Split questions, not individual records
    train_ids, test_ids = train_test_split(
        question_ids,
        test_size=0.30,
        random_state=SEED,
    )

    train_ids = set(train_ids)
    test_ids = set(test_ids)

    # 4. Assign all variants of each question together
    train_records = [
        record for record in records
        if record["question_id"] in train_ids
    ]

    test_records = [
        record for record in records
        if record["question_id"] in test_ids
    ]

    # 5. Confirm no question leaks across the split
    assert train_ids.isdisjoint(test_ids)
    assert len(train_records) + len(test_records) == len(records)

    # 6. Save both datasets
    save_csv(ANALYSIS_DIR / "train.csv", train_records)
    save_csv(ANALYSIS_DIR / "test.csv", test_records)

    print(f"Total questions: {len(question_ids)}")
    print(f"Training questions: {len(train_ids)}")
    print(f"Testing questions: {len(test_ids)}")
    print(f"Training records: {len(train_records)}")
    print(f"Testing records: {len(test_records)}")
    print("Question-level leakage: None")
    print(f"Saved train.csv and test.csv to {ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
