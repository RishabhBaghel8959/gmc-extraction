from __future__ import annotations
import json
import os
from pathlib import Path

from pdf_extractor import extract_document
from rule_based_extractor import extract_rule_based
from schema import GMCPolicyExtraction, build_skeleton_extraction
from llm_extractor import extract_with_llm, DEFAULT_MODEL


def _cross_check(llm_data: dict, rb) -> list[str]:
    warnings = []
    llm_insurer = (llm_data.get("insurer") or {}).get("insurer_name")
    if rb.insurer_name and llm_insurer and rb.insurer_name.lower() not in llm_insurer.lower() \
            and llm_insurer.lower() not in rb.insurer_name.lower():
        warnings.append(
            f"cross_check: rule-based insurer match ('{rb.insurer_name}') differs from "
            f"LLM insurer ('{llm_insurer}') — verify manually"
        )
    llm_dates = llm_data.get("previous_policy") or {}
    if rb.inception_date and llm_dates.get("inception_date") and \
            rb.inception_date.lower() not in str(llm_dates.get("inception_date")).lower():
        warnings.append(
            f"cross_check: rule-based start date ('{rb.inception_date}') differs from "
            f"LLM start date ('{llm_dates.get('inception_date')}') — verify manually"
        )
    return warnings


def process_pdf(pdf_path: str, use_llm: bool = True, model: str = DEFAULT_MODEL) -> dict:
    source_file = Path(pdf_path).name
    doc = extract_document(pdf_path)
    rb = extract_rule_based(doc.text)

    warnings = list(rb.warnings)
    method = "rule_based_fallback"
    used_model = None

    result_dict = build_skeleton_extraction(source_file, method)

    api_key_present = bool(os.environ.get("GEMINI_API_KEY"))
    if use_llm and api_key_present:
        try:
            llm_result = extract_with_llm(doc.text, model=model)
            merged = build_skeleton_extraction(source_file, "llm")
            # overlay LLM's answers onto the skeleton so any keys the model
            # omitted still come out schema-valid
            for section, value in llm_result.data.items():
                if section in merged and isinstance(merged[section], dict) and isinstance(value, dict):
                    merged[section].update(value)
                else:
                    merged[section] = value
            result_dict = merged
            method = "llm"
            used_model = model
            warnings.extend(llm_result.warnings)
            warnings.extend(_cross_check(llm_result.data, rb))
        except Exception as e:
            warnings.append(f"llm: extraction failed, fell back to rule-based only: {e}")
    elif use_llm and not api_key_present:
        warnings.append("llm: GEMINI_API_KEY not set — produced rule-based-only output")

    # Fill any still-empty top-level scalars from the rule-based pass as a last resort
    if not result_dict["insurer"].get("insurer_name") and rb.insurer_name:
        result_dict["insurer"]["insurer_name"] = rb.insurer_name
    if not result_dict["insurer"].get("tpa_name") and rb.tpa_name:
        result_dict["insurer"]["tpa_name"] = rb.tpa_name
    if not result_dict["previous_policy"].get("inception_date") and rb.inception_date:
        result_dict["previous_policy"]["inception_date"] = rb.inception_date
    if not result_dict["previous_policy"].get("renewal_date") and rb.renewal_date:
        result_dict["previous_policy"]["renewal_date"] = rb.renewal_date
    if not result_dict["previous_policy"].get("inception_premium") and rb.inception_premium:
        result_dict["previous_policy"]["inception_premium"] = rb.inception_premium
    if not result_dict["demographics"].get("total_lives_covered") and rb.total_lives_covered:
        result_dict["demographics"]["total_lives_covered"] = rb.total_lives_covered

    result_dict["metadata"] = {
        "source_file": source_file,
        "extraction_method": method,
        "model": used_model,
        "warnings": warnings,
    }

    # Final validation pass — raises loudly if something is structurally broken,
    # rather than silently writing a malformed JSON file.
    validated = GMCPolicyExtraction.model_validate(result_dict)
    return json.loads(validated.model_dump_json())


def process_directory(input_dir: str, output_dir: str, use_llm: bool = True, model: str = DEFAULT_MODEL) -> list[str]:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    written = []
    for pdf_path in sorted(Path(input_dir).glob("*.pdf")):
        print(f"Processing {pdf_path.name} ...")
        result = process_pdf(str(pdf_path), use_llm=use_llm, model=model)
        out_path = Path(output_dir) / f"{pdf_path.stem}.json"
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(str(out_path))
        print(f"  -> {out_path}  (method={result['metadata']['extraction_method']}, "
              f"warnings={len(result['metadata']['warnings'])})")
    return written
