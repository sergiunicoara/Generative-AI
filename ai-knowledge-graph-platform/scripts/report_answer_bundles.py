"""Report over a folder of answer bundles (no model, no database, no cost, writes nothing).

    python scripts/report_answer_bundles.py bundles/                       # quality summary
    python scripts/report_answer_bundles.py bundles/ --changed AD-2022-01 SB-OLD   # impact of changing documents

The summary includes the unsupported-statement rate; ``--changed`` lists the stored answers that cited any of
the named documents and flags those that would lose all of their support. Exits 1 when a bundle fails its
digest check, so a tampered file is never silently summarised.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from graphrag.retrieval.answer_bundle import (  # noqa: E402
    answers_affected_by, read_answer_bundle, summarize_bundles, verify_answer_bundle,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="folder containing *.json answer bundles")
    parser.add_argument("--changed", nargs="+", metavar="DOCUMENT", help="documents being superseded or amended")
    args = parser.parse_args(argv)

    paths = sorted(Path(args.folder).glob("*.json"))
    bundles = [read_answer_bundle(p) for p in paths]
    broken = [p.name for p, b in zip(paths, bundles) if not verify_answer_bundle(b)]
    if broken:
        print(f"FAILED digest check: {', '.join(broken)}")
        return 1
    report = {"summary": summarize_bundles(bundles)}
    if args.changed:
        report["affected"] = answers_affected_by(bundles, args.changed)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
