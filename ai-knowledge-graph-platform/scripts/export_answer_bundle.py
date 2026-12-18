"""Export or verify a tamper-evident answer bundle (no model, no database, no cost).

    python scripts/export_answer_bundle.py --result query_result.json --out bundle.json [--tenant acme]
    python scripts/export_answer_bundle.py --verify bundle.json

``--result`` is a ``QueryResult`` serialised as JSON (for example an API response body). ``--verify`` exits 1
when the bundle was changed after it was built.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from graphrag.retrieval.answer_bundle import (  # noqa: E402
    bundle_from_result, read_answer_bundle, verify_answer_bundle, write_answer_bundle,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--result", help="QueryResult JSON to export")
    parser.add_argument("--out", help="where to write the bundle (default: print to stdout)")
    parser.add_argument("--tenant", default="")
    parser.add_argument("--verify", help="bundle JSON to verify")
    args = parser.parse_args(argv)

    if args.verify:
        ok = verify_answer_bundle(read_answer_bundle(args.verify))
        print("OK: bundle is unchanged" if ok else "FAILED: bundle was changed or is malformed")
        return 0 if ok else 1
    if not args.result:
        parser.error("give --result to export or --verify to check a bundle")
    data = json.loads(Path(args.result).read_text(encoding="utf-8"))
    bundle = bundle_from_result(SimpleNamespace(**{
        "question": data.get("question", ""), "answer": data.get("answer", ""),
        "explanation": data.get("explanation"), "evidence_bundle": data.get("evidence_bundle"),
        "citations": data.get("citations", []), "valid_at": data.get("valid_at"),
        "transaction_at": data.get("transaction_at"),
    }), tenant=args.tenant)
    if args.out:
        print(f"wrote {write_answer_bundle(bundle, args.out)} (sha256 {bundle['digest'][:16]}...)")
    else:
        print(json.dumps(bundle, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
