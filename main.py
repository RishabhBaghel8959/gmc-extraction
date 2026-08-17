#!/usr/bin/env python3
"""
GMC Policy Extraction — CLI entry point.

Usage:
    python main.py                                  # process input/*.pdf -> output/*.json
    python main.py --input path/to.pdf               # process a single file
    python main.py --input-dir docs/ --output-dir out/
    python main.py --no-llm                          # force rule-based-only (no API calls)

Requires GEMINI_API_KEY in the environment (or a .env file) for the
LLM-based extraction path. Without it, the pipeline still runs and
produces schema-valid output using the rule-based fallback layer only.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from dotenv import load_dotenv
load_dotenv()

from pipeline import process_pdf, process_directory, DEFAULT_MODEL


def main():
    parser = argparse.ArgumentParser(description="Extract structured data from GMC policy PDFs.")
    parser.add_argument("--input", help="Path to a single PDF file")
    parser.add_argument("--input-dir", default="input", help="Directory of PDFs to process (default: input/)")
    parser.add_argument("--output-dir", default="output", help="Directory to write JSON to (default: output/)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini model to use (default: {DEFAULT_MODEL})")
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM calls; rule-based extraction only")
    args = parser.parse_args()

    if args.input:
        result = process_pdf(args.input, use_llm=not args.no_llm, model=args.model)
        out_path = Path(args.output_dir) / f"{Path(args.input).stem}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {out_path}")
    else:
        written = process_directory(args.input_dir, args.output_dir, use_llm=not args.no_llm, model=args.model)
        print(f"\nDone. Wrote {len(written)} file(s) to {args.output_dir}/")


if __name__ == "__main__":
    main()
