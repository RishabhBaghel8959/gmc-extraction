# GMC Policy Extraction & QMS Integration

An AI-powered pipeline that reads Group Medical Cover (GMC) insurance policy PDFs from
different insurers and TPAs, and extracts a defined set of policy fields into a single,
consistently-structured JSON schema suitable for integration into a Quality Management
System (QMS) — without relying on per-insurer templates.

## 1. Project overview

GMC policies vary enormously between insurers: different layouts, different terminology
for the same benefit ("Corporate Buffer" vs "Contingency Buffer" vs "Top-up Pool"), and
information scattered across prose, tables, endorsements, and annexures. This project's
core bet is that a template/regex-per-insurer approach doesn't scale to that variation,
but an LLM given the right schema and enough surrounding context does — so the system
uses layout-aware text/table extraction feeding a schema-constrained LLM call, with a
lightweight rule-based layer underneath for resilience and cross-checking.

Given five sample policies (Care Health x2, Liberty, GHI/Care Health, and a GMC renewal
policy), the pipeline produces one JSON file per PDF in `output/`.

## 2. Architecture / approach

```
                 ┌─────────────────┐
   policy.pdf →  │  pdf_extractor   │  pdfplumber: per-page text + tables,
                 │                  │  tables rendered inline as markdown grids
                 └────────┬─────────┘  so row/column relationships survive
                          │
                          │ combined text (page + table markers)
                          │
          ┌───────────────┴────────────────┐
          ▼                                 ▼
┌───────────────────┐            ┌────────────────────────┐
│ rule_based_        │            │ llm_extractor            │
│ extractor           │            │ (Claude, schema-guided   │
│ (regex/keyword:     │            │  JSON extraction,        │
│  insurer list,      │            │  chunked + merged for    │
│  dates, premium,    │            │  long documents,         │
│  lives covered)      │            │  self-repair on invalid  │
│  — no API key needed │            │  JSON)                   │
└──────────┬──────────┘            └────────────┬─────────────┘
           │                                     │
           └───────────────┬─────────────────────┘
                            ▼
                 ┌────────────────────┐
                 │     pipeline.py     │  merge (LLM primary, rule-based
                 │                      │  fills gaps + cross-checks),
                 │                      │  Pydantic validation
                 └──────────┬───────────┘
                            ▼
                    output/<name>.json
```

**Why this split, not a single LLM call with no safety net:** the rule-based layer means
the pipeline never fully fails — with no API key (or if a call errors) it still emits a
schema-valid JSON document with whatever regex/keyword matching could find, tagged
`"extraction_method": "rule_based_fallback"`. When the LLM does run, the rule-based
values for insurer name and policy dates are cross-checked against the LLM's answer, and
any disagreement is surfaced in `metadata.warnings` instead of silently trusting one
source — relevant given the assignment weights **accuracy** as the primary grading metric.

**Why an LLM at all, rather than pure regex/NLP:** the ~25 benefit fields (room rent
tiers, maternity sub-limits, waiting-period nesting, "Covered/Not Covered/Waived Off"
status mixed with monetary limits and free-text conditions) are exactly the kind of
insurer-specific phrasing variation that regex generalizes poorly to. A rules engine that
handles insurer A's wording and insurer B's wording is, in practice, still a
template-per-insurer system wearing a regex costume. An LLM given the schema and the raw
document text generalizes to insurer C without any code change — which is the explicit
adaptability requirement in the brief.

## 3. Technologies used

| Purpose | Library |
|---|---|
| PDF text + table extraction | [`pdfplumber`](https://github.com/jsvine/pdfplumber) |
| LLM extraction | [`google-genai`](https://github.com/googleapis/python-genai) (Gemini API) |
| Schema definition + validation | [`pydantic`](https://docs.pydantic.dev/) v2 |
| Config | `python-dotenv` |
| Tests | `pytest` |

**Gemini API:** the LLM extraction path calls Gemini (`gemini-2.5-flash` by
default, overridable via `GEMINI_MODEL`) and requires a `GEMINI_API_KEY`. Gemini offers
a free tier with model-specific rate limits. Without a key, the pipeline still runs end-to-end on the
rule-based fallback path (see §9).

## 4. Setup instructions

```bash
git clone <this-repo-url>
cd gmc-extraction
python3 -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
cp .env.example .env      # then paste your GEMINI_API_KEY into .env
```

## 5. How to run

```bash
# Process every PDF in input/ -> output/*.json  (uses the LLM if a key is set)
python main.py

# Process a single file
python main.py --input path/to/policy.pdf

# Force the rule-based-only path (no API calls, e.g. to sanity-check the pipeline)
python main.py --no-llm

# Run the (no-API-key-required) smoke tests
pytest tests/ -v
```

The 5 provided sample PDFs are already checked into `input/`; `python main.py` with a
valid key regenerates `output/*.json` from them (not hardcoded — see §9's note on this).

## 6. Extraction methodology

1. **`pdf_extractor.py`** opens each PDF with `pdfplumber` and, per page, extracts prose
   text and any detected tables *separately*, then recombines them with `=== PAGE N ===`
   and `[TABLE N.k]` markers. Tables are rendered as markdown grids inline at the point
   they occur, rather than letting a flat text dump scramble table columns into
   unreadable runs — this matters because a lot of the target fields (room rent /
   ICU-by-SI-tier, demographic counts, SI tiers) live in tables, not prose.
2. **`rule_based_extractor.py`** runs regex/keyword matching for insurer name (against a
   curated list of common Indian GMC insurers/TPAs), policy start/end dates, premium, and
   total lives covered. This always runs, LLM or not.
3. **`llm_extractor.py`** sends the combined document text to Gemini with a system prompt
   containing the full JSON Schema (generated from the Pydantic models in `schema.py`, so
   there's one source of truth) and explicit extraction rules (see prompt in that file —
   e.g. "match by meaning not exact phrasing", "preserve nested conditions in `notes`
   instead of collapsing them"). The response is parsed as raw JSON and validated against
   the Pydantic schema; if it fails validation, one repair round-trip is attempted with
   the validation error fed back to the model before giving up on that document and
   falling back to the rule-based layer.
   - **Chunking:** documents over ~30k characters are split by page into overlapping
     chunks (the brief mentions policies up to 50-80 pages; the 5 samples are all 3-6
     pages and fit in a single call, but the chunking path exists for larger documents).
     Per-chunk results are merged field-by-field — first non-"Not Mentioned" status wins
     for benefit fields, first non-null wins for scalars, lists are unioned.
   - **Why not Anthropic's native structured-outputs grammar (`output_config.format`)?**
     That feature compiles your JSON Schema into a constrained-decoding grammar, but it
     has documented complexity limits (24 optional parameters / 16 union-type parameters
     per request). This schema has ~25 nested benefit objects, each with 3 optional
     fields (`value`, `notes`, `source_snippet`) — comfortably past that ceiling, and it
     fails to compile. Splitting into many smaller structured-output calls (one per
     benefit category) would work around this but multiplies API calls ~8x for little
     accuracy benefit, so instead the schema is sent as *documentation* in the prompt and
     enforced client-side via Pydantic + the repair retry above — the standard pattern
     before structured outputs existed, and one that scales to schemas this size.
4. **`pipeline.py`** builds an all-"Not Mentioned" skeleton (so the output is always
   schema-shaped even for fields nobody found), overlays the LLM's answer on top,
   fills any still-empty top-level scalars from the rule-based pass, cross-checks
   insurer name and dates between the two sources, and does a final Pydantic validation
   pass before writing JSON — so a malformed document never silently reaches `output/`.

## 7. JSON schema / mapping logic

Every benefit-like field (room rent, ICU, all 12 "other benefits", waiting periods,
maternity sub-fields, infertility/ambulance, buffer/waiver) uses **one uniform shape**:

```json
{
  "status": "Covered | Not Covered | Waived Off | Applied | Not Mentioned",
  "value": "human-readable limit, e.g. '2% of SI per day, max Rs. 50,000' or '30 days'",
  "notes": "nested conditions/exceptions the schema can't express structurally",
  "source_snippet": "short verbatim excerpt, for a human reviewer to audit quickly"
}
```

This is a deliberate design choice for QMS integration: downstream code that consumes
this JSON only has to understand **one** pattern to read all ~25 benefit fields, instead
of a different shape per benefit type. The full schema (source of truth: `src/schema.py`,
Pydantic models) covers:

- `insurer` — insurer name, TPA name
- `previous_policy` — inception/renewal date, tenure, premium
- `policy_structure` — family structure, Sum Insured tiers
- `demographics` — employee/spouse/children/parent counts, total lives
- `room_rent_hospitalization`, `maternity`, `waiting_periods`, `other_benefits`,
  `infertility_ambulance`, `buffer_waiver` — the benefit fields above
- `metadata` — source file, extraction method used, model, and any warnings
  (cross-check disagreements, chunking notes, fallback reasons)

Run `PYTHONPATH=src python3 -c "from schema import gmc_tool_schema; import json;
print(json.dumps(gmc_tool_schema(), indent=2))"` to print the full JSON Schema.

## 8. Assumptions made

- Input documents are text-based PDFs (confirmed for all 5 samples — none required OCR).
  A scanned/image-only PDF would currently extract little to no text; adding an OCR
  fallback (e.g. Tesseract) is a natural next step, not implemented here (see §10).
- **`Policy liberty 2022-2023.pdf` and `Net Catalyst - GPA - Policy Copy - 2022-23.pdf`
  in the provided sample set are byte-for-byte identical files** (verified by hash) —
  this looks like a duplicate in the provided sample set rather than two distinct
  policies, so both are processed independently and (correctly) produce identical output.
- Where a document expresses a benefit ambiguously, the LLM is instructed to prefer
  recording the specific value/condition in `notes` over forcing it into a single
  `status` enum value.
- "Not Mentioned" is used (rather than guessing "Not Covered") when a field genuinely
  doesn't appear in the document — an absent benefit is not the same claim as an
  explicitly excluded one, and QMS staff should be able to tell the difference.

## 9. Known limitations

- **No OCR path.** Scanned/image PDFs would need Tesseract or a vision-LLM pass added to
  `pdf_extractor.py`; out of scope for the provided (text-based) samples.
- **Accuracy is bounded by the underlying LLM call**, not by this repo's code — the
  `source_snippet` field exists specifically so a human reviewer can spot-check extracted
  values against the original text quickly rather than trusting the JSON blindly.
- **`output/*.json` in this repo reflects whatever was run last** — per the assignment's
  instruction not to hand-craft expected output, these files are only ever produced by
  running `python main.py`, never edited by hand. If you re-run with a different model or
  after a prompt change, they'll change too.
- **Cross-checking is currently limited to insurer name and policy dates** — extending it
  to premium and SI tiers would tighten the accuracy story further.
- The rule-based insurer/TPA lists (`rule_based_extractor.py`) are a fixed set of common
  Indian GMC insurers/TPAs; an insurer outside that list simply won't get a rule-based
  cross-check (the LLM path is unaffected, since it doesn't depend on that list).

## 10. Future improvements

- OCR fallback for scanned documents.
- Confidence scoring per field (e.g. agreement between two independent LLM passes).
- Expand cross-checking to premium and SI tiers.
- Batch/async processing for large document sets.
