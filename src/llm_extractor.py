"""
LLM-based extraction — the primary engine for the ~25 benefit fields
that vary too much in insurer phrasing for regex to generalize across.

Design notes (see README > Methodology for the full write-up):

- We do NOT use Anthropic's native `output_config.format` / strict
  structured-output grammar compilation here. This schema has ~25
  nested optional benefit objects (~75 optional leaf parameters),
  which is well past the documented complexity limits for compiled-
  grammar structured outputs (24 optional params / 16 union-type
  params per request) and would fail to compile. Instead we prompt
  with the JSON Schema as *documentation*, ask for raw JSON back, and
  validate client-side with Pydantic — the pre-2025 but still
  perfectly reliable pattern, and one that scales to a schema this size.
- One repair round-trip is attempted if the first response doesn't
  validate, feeding the Pydantic error back to the model. If that also
  fails, the caller falls back to the rule-based skeleton rather than
  crashing the whole document.
- Documents are chunked by page if long (the assignment mentions
  policies up to 50-80 pages, well beyond our 3-6 page samples), and
  per-chunk results are merged field-by-field.
"""

from __future__ import annotations
import json
import os
import re
from dataclasses import dataclass

from google import genai
from google.genai import types
from pydantic import ValidationError

from schema import GMCPolicyExtraction, gmc_tool_schema, build_skeleton_extraction

# Gemini 2.5 Flash supports JSON output and is available on the Gemini API.
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
MAX_CHARS_PER_CHUNK = 30_000  # ~8k tokens; comfortably under context limits with room for the schema+prompt
CHUNK_OVERLAP_PAGES = 1

SYSTEM_PROMPT = """You are a document-intelligence extraction engine for Group Medical Cover \
(GMC) insurance policy documents. You will be given the raw text (including tables rendered \
as markdown) of one policy document. Extract the fields defined by the JSON Schema below and \
return ONLY a single JSON object matching that schema — no markdown code fences, no commentary, \
no text before or after the JSON.

Rules:
- If a field is genuinely not present anywhere in the document, use status "Not Mentioned" (or \
  the closest allowed enum value) rather than guessing.
- Preserve nested conditions, exceptions, and metro/non-metro or tier-based splits in the \
  `notes` field rather than collapsing them into a single number.
- `value` should read the way a human would state the limit (e.g. "2% of SI per day, max \
  Rs. 50,000", "30 days", "Waived for existing members"), not a bare number.
- Different insurers use different words for the same thing (e.g. "Corporate Buffer" vs \
  "Contingency Buffer" vs "Top-up Pool" all mean the same field) — match by meaning, not \
  exact phrasing.
- `source_snippet` should be a short verbatim excerpt (<=20 words) so a human can audit the \
  extraction quickly.

JSON Schema:
{schema}
"""

REPAIR_SUFFIX = """

Your previous response did not validate against the schema. Validation error:
{error}

Previous response:
{previous}

Return a corrected JSON object — ONLY the JSON, nothing else."""


@dataclass
class LLMExtractionResult:
    data: dict  # validated, schema-shaped dict (without 'metadata')
    warnings: list[str]


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    return m.group(1) if m else text


def _split_into_chunks(document_text: str) -> list[str]:
    if len(document_text) <= MAX_CHARS_PER_CHUNK:
        return [document_text]

    pages = re.split(r"(?=\n=== PAGE \d+ ===)", document_text)
    pages = [p for p in pages if p.strip()]
    chunks, current, current_len = [], [], 0
    for page in pages:
        if current and current_len + len(page) > MAX_CHARS_PER_CHUNK:
            chunks.append("".join(current))
            current = current[-CHUNK_OVERLAP_PAGES:] if CHUNK_OVERLAP_PAGES else []
            current_len = sum(len(p) for p in current)
        current.append(page)
        current_len += len(page)
    if current:
        chunks.append("".join(current))
    return chunks


def _call_gemini(client: genai.Client, model: str, document_text: str) -> dict:
    schema_json = json.dumps(gmc_tool_schema(), indent=2)
    system = SYSTEM_PROMPT.format(schema=schema_json)

    response = client.models.generate_content(
        model=model,
        contents=document_text,
        config=types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            max_output_tokens=8000,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        ),
    )
    raw_text = response.text or ""
    if not raw_text:
        raise RuntimeError("Gemini returned no text response")
    raw_text = _strip_code_fences(raw_text)

    try:
        parsed = json.loads(raw_text)
        GMCPolicyExtraction.model_validate({**parsed, "metadata": {
            "source_file": "_", "extraction_method": "llm", "warnings": [],
        }})
        return parsed
    except (json.JSONDecodeError, ValidationError) as e:
        repair_msg = REPAIR_SUFFIX.format(error=str(e)[:2000], previous=raw_text[:4000])
        response2 = client.models.generate_content(
            model=model,
            contents=f"{document_text}{repair_msg}",
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                max_output_tokens=8000,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )
        raw_text2 = _strip_code_fences(response2.text or "")
        if not raw_text2:
            raise RuntimeError("Gemini returned no text response during repair")
        parsed2 = json.loads(raw_text2)  # let this raise if it fails again — caller handles it
        GMCPolicyExtraction.model_validate({**parsed2, "metadata": {
            "source_file": "_", "extraction_method": "llm", "warnings": [],
        }})
        return parsed2


def _merge_chunk_results(results: list[dict]) -> dict:
    """Merge per-chunk extractions field by field.

    For scalar fields: first non-null value wins.
    For benefit fields: first status != 'Not Mentioned' wins; if none, stays Not Mentioned.
    For list fields: union, order-preserving.
    """
    if len(results) == 1:
        return results[0]

    def merge_node(nodes: list):
        first = nodes[0]
        if isinstance(first, dict):
            if set(first.keys()) == {"status", "value", "notes", "source_snippet"}:
                for n in nodes:
                    if n.get("status") != "Not Mentioned":
                        return n
                return first
            merged = {}
            for key in first.keys():
                merged[key] = merge_node([n.get(key) for n in nodes])
            return merged
        if isinstance(first, list):
            seen, out = set(), []
            for n in nodes:
                for item in (n or []):
                    if item not in seen:
                        seen.add(item)
                        out.append(item)
            return out
        for n in nodes:
            if n is not None:
                return n
        return None

    return merge_node(results)


def extract_with_llm(document_text: str, model: str = DEFAULT_MODEL) -> LLMExtractionResult:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")

    client = genai.Client(api_key=api_key)
    chunks = _split_into_chunks(document_text)
    warnings = []
    if len(chunks) > 1:
        warnings.append(f"llm: document split into {len(chunks)} chunks for extraction")

    chunk_results = []
    failures = []
    for i, chunk in enumerate(chunks, start=1):
        try:
            chunk_results.append(_call_gemini(client, model, chunk))
        except Exception as e:
            error = f"llm: chunk {i}/{len(chunks)} failed: {e}"
            warnings.append(error)
            failures.append(error)

    if not chunk_results:
        raise RuntimeError(
            "All LLM extraction attempts failed: " + "; ".join(failures)
        )

    merged = _merge_chunk_results(chunk_results)
    return LLMExtractionResult(data=merged, warnings=warnings)
