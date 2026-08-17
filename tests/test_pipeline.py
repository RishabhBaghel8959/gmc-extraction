"""
Smoke tests — none of these call the Anthropic API, so they run for
anyone cloning the repo without a key. They check the parts of the
pipeline that don't depend on live LLM output: PDF extraction, the
rule-based layer, and that the pipeline always emits schema-valid JSON
even with no key configured.

Run with: pytest tests/  (or: python -m pytest tests/)
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pdf_extractor import extract_document
from rule_based_extractor import extract_rule_based
from schema import GMCPolicyExtraction
from pipeline import process_pdf
from llm_extractor import _call_gemini
from schema import build_skeleton_extraction

INPUT_DIR = Path(__file__).parent.parent / "input"


def _sample_pdfs():
    return sorted(INPUT_DIR.glob("*.pdf"))


def test_input_pdfs_present():
    assert _sample_pdfs(), "No sample PDFs found in input/ — smoke tests need at least one"


def test_pdf_extraction_yields_text_and_pages():
    for pdf in _sample_pdfs():
        doc = extract_document(str(pdf))
        assert doc.num_pages > 0
        assert len(doc.text) > 200, f"{pdf.name}: suspiciously little text extracted"


def test_rule_based_extractor_runs_without_error():
    for pdf in _sample_pdfs():
        doc = extract_document(str(pdf))
        result = extract_rule_based(doc.text)
        assert result is not None


def test_pipeline_produces_schema_valid_json_without_api_key():
    """The core resilience guarantee: no key -> still valid, well-formed output."""
    for pdf in _sample_pdfs():
        result = process_pdf(str(pdf), use_llm=False)
        # will raise if the shape is wrong
        GMCPolicyExtraction.model_validate(result)
        assert result["metadata"]["extraction_method"] == "rule_based_fallback"
        assert result["metadata"]["source_file"] == pdf.name


def test_output_is_json_serializable():
    for pdf in _sample_pdfs():
        result = process_pdf(str(pdf), use_llm=False)
        json.dumps(result)  # raises on non-serializable content


def test_json_output_can_be_written_as_utf8(tmp_path):
    output_path = tmp_path / "policy.json"
    output_path.write_text(
        json.dumps({"premium": "₹ 1,000"}, ensure_ascii=False), encoding="utf-8"
    )
    assert "₹" in output_path.read_text(encoding="utf-8")


def test_gemini_request_uses_json_output():
    """The SDK call stays local while checking the Gemini request contract."""
    expected = build_skeleton_extraction("sample.pdf", "llm")
    expected.pop("metadata")

    class FakeModels:
        def __init__(self):
            self.kwargs = None

        def generate_content(self, **kwargs):
            self.kwargs = kwargs
            return SimpleNamespace(text=json.dumps(expected))

    models = FakeModels()
    client = SimpleNamespace(models=models)
    result = _call_gemini(client, "gemini-test", "policy text")

    assert result == expected
    assert models.kwargs["model"] == "gemini-test"
    assert models.kwargs["config"].response_mime_type == "application/json"
    assert models.kwargs["config"].automatic_function_calling.disable is True


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
