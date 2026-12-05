# Can LLMs Recognize Missing Evidence?
### CS 388: Natural Language Processing | UT Austin | Fall 2026

**Evaluating whether confidence reflects the evidence available, not merely whether an answer sounds correct.**

This NLP research project studies how LLM self-assessment and independent natural language inference (NLI) respond when evidence supporting a fixed claim is removed or contradicted. It also tests whether logistic-regression calibration and combining both signals improve evidence-support prediction and selective answering.

## Pipeline

```mermaid
flowchart TD
    A[100 HotpotQA questions<br/>with annotated supporting facts] --> B[Nemotron generates candidate answer<br/>and fixed declarative claim]
    B --> C[Evidence construction]
    C --> C1[Complete: 100 pairs]
    C --> C2[Missing: 100 pairs]
    C --> C3[Contradictory: 62 reviewed pairs]
    C1 --> D[262 claim–evidence pairs]
    C2 --> D
    C3 --> D
    D --> E[Nemotron 3 Ultra<br/>self-assessed support confidence]
    D --> F[DeBERTaV3 NLI<br/>entailment probability]
    E --> G[Scores and reference support labels]
    F --> G
    G --> H[Question-grouped split<br/>185 train / 77 test]
    H --> I[Four methods:<br/>Nemotron raw · Nemotron calibrated<br/>DeBERTa raw · calibrated hybrid]
    I --> J[Evaluation:<br/>evidence sensitivity · AUROC · Brier · AURC]
```

Claims remain **fixed** across the evidence conditions, so the experiment isolates the effect of changing evidence rather than regenerating answers. Removing the final supporting sentence does **not** necessarily make a claim unsupported; labels distinguish true support loss from cases where enough evidence remains.

## Models and methods

- **NVIDIA Nemotron 3 Ultra (550B-A55B):** Generates candidate claims and provides evidence-support confidence scores.
- **DeBERTaV3 NLI:** Supplies an independent entailment-probability signal.
- **Logistic regression:** Calibrates Nemotron confidence alone or combines Nemotron and DeBERTa scores.
- **Selective answering:** Ranks claims by predicted evidence support and evaluates the trade-off between coverage and accepting unsupported claims.

## Results

Evaluated on **77 held-out claim–evidence pairs**, with question identifiers grouped across the 70/30 question split:

| Method | AUROC ↑ | Brier score ↓ | AURC ↓ |
|---|---:|---:|---:|
| Nemotron raw | 0.9686 | 0.1113 | 0.3909 |
| Nemotron calibrated | 0.9686 | 0.0725 | 0.3909 |
| DeBERTa raw | 0.8901 | 0.1786 | 0.4296 |
| **Hybrid calibrated** | **0.9769** | **0.0594** | **0.3779** |

Across **62 paired cases where removing evidence eliminated support**, mean confidence fell by **0.794** for Nemotron and **0.741** for DeBERTa. Both models reduced their scores in **95.2%** of those cases.

The hybrid performed best on this test set, although improvements over Nemotron alone were modest. AURC measures the rate of *unsupported accepted claims*, not the factual error rate of generated answers.

## Repository structure

```text
data/                    # HotpotQA preparation and evidence perturbation
models/                  # Nemotron API client and DeBERTa NLI scoring
evaluation/
  run_benchmark.py       # Benchmark orchestration
  generate_contradictions.py
  analysis/              # Data preparation, grouped split,
                         # calibration, metrics, sensitivity, plots
```

## Setup and reproducibility

Install the project's Python dependencies (including PyTorch, Transformers, scikit-learn, NumPy, Matplotlib, and the OpenAI-compatible API client) in a compatible Python environment. Configure the LLM provider credentials using local environment variables; **never commit API keys**.

The orchestration entry point is `evaluation/run_benchmark.py`. Analysis scripts reside in `evaluation/analysis/` and can be invoked as Python modules from the repository root, subject to their expected input files. The experiment uses random seed **42** for the question-grouped split.

**Note:** The `results/` directory—including generated claims, model scores, annotations, calibration outputs, and figures—is intentionally not published. The source code is provided, but reproducing the reported metrics requires regenerating the intermediate data and conducting the evidence-label review. The data and results are not automatically recreated by cloning this repository.

## Limitations

This is a small, controlled benchmark drawn from 100 HotpotQA questions, with synthetically constructed missing and contradictory evidence. Reference labels involved annotation/review and may reflect annotation subjectivity; the annotation process should not be interpreted as independent gold-standard labeling without further validation. Results from a single held-out split do not establish generalization to real-world retrieval failures.

