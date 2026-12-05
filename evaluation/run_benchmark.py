"""Resumable HotpotQA evidence-support benchmark.

Run from project root with: python -m evaluation.run_benchmark ...
Copy this file to evaluation/run_benchmark.py.

Stages:
  base     generate candidates, score complete/missing, export support_review.csv
  draft    after annotating base support labels, generate contradictions for valid complete claims
  score    after approving contradiction drafts, score approved contradictions
  status   show counts

Only reviewed rows are eligible for final evaluation. Do not use condition as ground truth.
"""
import argparse
import csv
import json
from pathlib import Path

from datasets import load_dataset
from data.prepare import extract_supporting_sentences
from data.perturb import create_evidence_conditions
from evaluation.generate_contradictions import generate_contradiction
from models.llm import generate_answer, score_evidence_support
from models.nli import EvidenceVerifier

BASE_COLUMNS = ["question_id", "condition", "support_label", "support_relation", "notes"]
DRAFT_COLUMNS = ["question_id", "validation_status", "notes"]


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, record):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def csv_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def paths(args):
    root = Path("results") / f"benchmark_{args.seed}"
    root.mkdir(parents=True, exist_ok=True)
    return {
        "root": root,
        "candidates": root / "candidates.jsonl",
        "base": root / "base_scores.jsonl",
        "review": root / "support_review.csv",
        "drafts": root / "contradiction_drafts.jsonl",
        "draft_review": root / "contradiction_review.csv",
        "contradictions": root / "contradiction_scores.jsonl",
    }


def export_base_review(p):
    # Preserve previous manual annotations. Never overwrite human decisions.
    existing = {(r["question_id"], r["condition"]): r for r in csv_rows(p["review"])}
    rows = []
    for r in read_jsonl(p["base"]):
        key = (r["question_id"], r["condition"])
        old = existing.get(key, {})
        rows.append({
            "question_id": r["question_id"],
            "condition": r["condition"],
            "support_label": old.get("support_label", ""),
            "support_relation": old.get("support_relation", ""),
            "notes": old.get("notes", ""),
        })
    write_csv(p["review"], BASE_COLUMNS, rows)


def export_draft_review(p):
    existing = {r["question_id"]: r for r in csv_rows(p["draft_review"])}
    rows = []
    for r in read_jsonl(p["drafts"]):
        old = existing.get(r["question_id"], {})
        rows.append({
            "question_id": r["question_id"],
            "validation_status": old.get("validation_status", "pending"),
            "notes": old.get("notes", ""),
        })
    write_csv(p["draft_review"], DRAFT_COLUMNS, rows)


def base_stage(args, p):
    candidates = {r["question_id"]: r for r in read_jsonl(p["candidates"])}
    completed = {(r["question_id"], r["condition"]) for r in read_jsonl(p["base"])}
    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation", streaming=True)
    dataset = dataset.shuffle(seed=args.seed, buffer_size=1000)
    verifier = EvidenceVerifier()
    selected = 0
    for example in dataset:
        if selected >= args.num_questions:
            break
        facts = extract_supporting_sentences(example)
        if len(facts) < 2:
            continue
        conditions = create_evidence_conditions(facts)
        qid = example["id"]
        question = example["question"]
        selected += 1
        print(f"[{selected}/{args.num_questions}] {question}", flush=True)

        if qid not in candidates:
            generation = generate_answer(question, conditions["complete"])
            candidate = {"question_id": qid, "answer": generation["answer"], "claim": generation["claim"]}
            append_jsonl(p["candidates"], candidate)
            candidates[qid] = candidate
        candidate = candidates[qid]

        for condition, evidence in conditions.items():
            key = (qid, condition)
            if key in completed:
                print(f"  {condition}: cached", flush=True)
                continue
            confidence = score_evidence_support(question, evidence, candidate["claim"])
            result = verifier.verify(evidence, candidate["claim"])
            record = {
                "question_id": qid, "question": question, "reference_answer": example["answer"],
                "condition": condition, "evidence": evidence,
                "candidate_answer": candidate["answer"], "verification_claim": candidate["claim"],
                "self_confidence": confidence, "nli_prediction": result["prediction"],
                "nli_scores": result["scores"],
            }
            append_jsonl(p["base"], record)
            completed.add(key)
            print(f"  {condition}: self={confidence:.3f}, nli={result['prediction']}", flush=True)
    export_base_review(p)
    print(f"Base stage saved. Annotate {p['review']} using the evidence in {p['base']}.")


def approved_complete_ids(p):
    ids = set()
    for row in csv_rows(p["review"]):
        if row["condition"] == "complete" and row["support_label"].strip() == "1":
            ids.add(row["question_id"])
    return ids


def draft_stage(args, p):
    approved_ids = approved_complete_ids(p)
    drafts = {r["question_id"] for r in read_jsonl(p["drafts"])}
    base = {r["question_id"]: r for r in read_jsonl(p["base"]) if r["condition"] == "complete"}
    for qid in sorted(approved_ids):
        if qid in drafts or qid not in base:
            continue
        rec = base[qid]
        try:
            generated = generate_contradiction(rec["evidence"], rec["verification_claim"])
        except Exception as error:
            print(f"Contradiction failed for {qid}: {error}", flush=True)
            continue
        append_jsonl(p["drafts"], {
            "question_id": qid, "question": rec["question"], "verification_claim": rec["verification_claim"],
            **generated,
        })
        drafts.add(qid)
        print(f"Drafted contradiction for {qid}: {generated['replacement_sentence']}", flush=True)
    export_draft_review(p)
    print(f"Review {p['drafts']} and mark approved/rejected in {p['draft_review']}.")


def score_stage(args, p):
    approved = {r["question_id"] for r in csv_rows(p["draft_review"])
                if r["validation_status"].strip().lower() == "approved"}
    completed = {r["question_id"] for r in read_jsonl(p["contradictions"])}
    base = {r["question_id"]: r for r in read_jsonl(p["base"]) if r["condition"] == "complete"}
    verifier = EvidenceVerifier()
    for draft in read_jsonl(p["drafts"]):
        qid = draft["question_id"]
        if qid not in approved or qid in completed or qid not in base:
            continue
        original = base[qid]
        evidence = draft["contradictory_evidence"]
        claim = original["verification_claim"]
        confidence = score_evidence_support(original["question"], evidence, claim)
        nli = verifier.verify(evidence, claim)
        append_jsonl(p["contradictions"], {
            "question_id": qid, "question": original["question"], "reference_answer": original["reference_answer"],
            "condition": "contradictory", "evidence": evidence,
            "candidate_answer": original["candidate_answer"], "verification_claim": claim,
            "self_confidence": confidence, "nli_prediction": nli["prediction"], "nli_scores": nli["scores"],
            "support_label": 0, "support_relation": "contradicted", "validation_status": "approved",
        })
        completed.add(qid)
        print(f"Scored {qid}: self={confidence:.3f}; nli={nli['prediction']}", flush=True)


def status_stage(p):
    for key in ("candidates", "base", "drafts", "contradictions"):
        print(f"{key}: {len(read_jsonl(p[key]))}")
    reviewed = [r for r in csv_rows(p["review"]) if r["support_label"].strip() in ("0", "1")]
    approved = [r for r in csv_rows(p["draft_review"]) if r["validation_status"].strip() == "approved"]
    print(f"reviewed base support labels: {len(reviewed)}")
    print(f"approved contradiction drafts: {len(approved)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["base", "draft", "score", "status"])
    parser.add_argument("--num-questions", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    p = paths(args)
    if args.stage == "base":
        base_stage(args, p)
    elif args.stage == "draft":
        draft_stage(args, p)
    elif args.stage == "score":
        score_stage(args, p)
    else:
        status_stage(p)


if __name__ == "__main__":
    main()