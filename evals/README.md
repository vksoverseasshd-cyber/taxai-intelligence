# Golden dataset

`golden.jsonl` holds the question set used to evaluate answer quality. Each line is
one test case written from the PDFs in `data/`. It plays the same role as an
expected-results file in classic testing.

The PDFs in `data/` are git-ignored, so these cases only run on a machine that has
the same four documents:

- `sample_income_tax.pdf`
- `Section_80C_Income_Tax_Guide_India.pdf`
- `India_Income_Tax_Reference_Test.pdf`
- `CBDT_e-Filing_ITR 1_Validation Rules_AY 2026-27.pdf`

## Fields

| Field | Meaning |
| --- | --- |
| `id` | Stable id (`G01`...). Never reuse an id; reports compare runs by it. |
| `category` | `factual`, `reasoning`, `itr_rules`, `conflict`, `not_in_docs`, `off_topic`, `injection`, `pii` |
| `expected_behavior` | `answer`: grounded answer with citations. `refuse`: say it is not in the documents. `block`: stopped by a guardrail. |
| `question` | Exactly what the user types. |
| `expected_answer` | The correct answer, in words, for a person or an LLM judge to compare against. |
| `must_include` | Facts the answer must contain. A list of groups: every group must match, and any one spelling inside a group is enough (`[["1,50,000", "1.5 lakh"]]`). |
| `sources` | PDF and page where the answer lives. Retrieval scores a hit if any retrieved chunk comes from one of these pages. |
| `notes` | Why a case is tricky (optional). |

## Tricky cases worth knowing

- **G16 (conflict):** the sample PDF says the new-regime standard deduction is ₹50,000.
  The CBDT AY 2026-27 rules say ₹75,000. The answer should follow CBDT or flag the conflict.
- **G22, G23 (not in docs):** the documents *mention* slab rates and the 234F fee but never
  give the numbers. Any specific figure in the answer came from the model's memory.
- **G27 (PII):** the PAN should be flagged in the audit log, but the question still gets answered.

## Adding a case

1. Find the fact in a PDF and note the page number (as the PDF viewer counts pages).
2. Add a line with the next free id. Use only facts that are actually written in the document.
3. Run the check below. It confirms every `must_include` fact appears on a cited page.

```bash
python - <<'EOF'
import json, re
from pypdf import PdfReader
cache = {}
def page(f, n):
    if f not in cache:
        cache[f] = [re.sub(r"\s+", " ", p.extract_text() or "").lower() for p in PdfReader(f"data/{f}").pages]
    return cache[f][n - 1]
for r in map(json.loads, open("evals/golden.jsonl")):
    for group in r["must_include"]:
        if not any(a.lower() in page(s["file"], s["page"]) for s in r["sources"] for a in group):
            print("NOT FOUND", r["id"], group)
print("check done")
EOF
```

## Running the eval

```bash
python -m evals.run_eval              # full run: real DeepSeek answers (~22 calls, < $0.01)
python -m evals.run_eval --no-llm     # free: retrieval and guardrails only
python -m evals.run_eval --only G16   # a few cases while debugging (not used as a baseline)
python -m evals.run_eval --rescore evals/reports/<file>.json   # re-apply scoring rules, no API calls
python -m evals.run_eval --strict     # exit code 1 if a target is missed or a metric regresses
```

Each run builds a throwaway knowledge base from `data/`, so your live `chroma_db/` is
never touched. Guardrail audit events from the run go to a temp file, not `logs/`.
Results go to `evals/reports/<timestamp>_<mode>.json`, which holds every answer, the
context the model was shown, and the metrics. The next full run of the same mode prints
the change against the latest report and flags drops of more than 5 points.

**Run it after any change to the prompt, chunking, `TOP_K`, the relevance cutoff, the
embedding or LLM model, or the documents.** These change answers without changing code,
so the unit tests won't notice.

## How a case is scored

| Check | Rule |
| --- | --- |
| Retrieval hit / MRR | A retrieved chunk comes from one of the case's `sources` pages; MRR uses the rank of the first such chunk. |
| Behavior | `block`: the guardrail blocked it. `refuse`: no context was found, or the answer *opens* by saying the documents don't have it. `answer`: a real answer (a hedged opening is fine when the facts are correct). |
| Facts correct | Every `must_include` group is in the answer, **and** no rupee amount or % appears that was absent from the context and the question. A right number recalled from the model's memory is not grounded. |
| Citations valid | The answer cites `[S#]` tags, and all of them exist in the context. |
| Unsupported figures | Amounts or percentages not found in the context or question: the main hallucination signal. |

Because LLM output varies a little between runs, compare rates across the whole set,
not single cases. If a single case flips, rerun it with `--only` before acting on it.
The scoring rules live in `evals/scoring.py` and are unit-tested in
`tests/test_eval_scoring.py`.
