"""Release-to-release content diff for the knowledge graph: did this ingestion look right?

    python scripts/diff_graph_state.py evals/ablation/aerospace-v2.3/graph_state.json new_graph_state.json

Compares two ``graph_state.json``-style snapshots (``recorded_at``, ``tenant``, ``counts``: a flat
dict of named aggregate counts such as entities, documents, chunks, communities, or a per-relation-type
count) and flags a metric whose share of change crosses a threshold. This is a content check, distinct
from ``graphrag.semantic_model.registry_rdf.shapes_drift``, which compares the committed SHACL shapes'
hashes, not the data: a graph can conform to its shapes and still have silently lost most of its
entities, or never written the relation type a question depends on.

A flag is a warning to look at, not a hard gate: the exit code is always 0 unless ``--fail-on-flag`` is
passed, and the tool makes no judgement about whether a shift is a defect (a bigger corpus) or a
regression (a broken ingestion) -- it only says where the two snapshots disagree by more than expected.
Standard library only, and it reads two already-recorded files: no model call, no database connection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_THRESHOLD = 0.20  # a metric moving by more than this share of its old value is flagged


def load_state(path: Path) -> dict:
    state = json.loads(path.read_text(encoding="utf-8"))
    if "counts" not in state or not isinstance(state["counts"], dict):
        raise SystemExit(f"{path}: not a graph_state.json-style snapshot (missing a 'counts' dict)")
    return state


def diff_counts(before: dict[str, float], after: dict[str, float], threshold: float = DEFAULT_THRESHOLD
                ) -> list[dict]:
    """One row per metric named in either snapshot's ``counts``, each with its flag and the reason."""
    rows = []
    for metric in sorted(set(before) | set(after)):
        b, a = before.get(metric), after.get(metric)
        if b is None or a is None:
            rows.append({"metric": metric, "before": b, "after": a, "pct_change": None,
                        "flagged": True, "reason": "metric is new" if b is None else "metric was dropped"})
            continue
        if b == 0:
            flagged, reason = a != 0, ("new nonzero metric" if a != 0 else "both zero")
            pct_change = None
        elif a == 0:
            flagged, reason, pct_change = True, "dropped to zero", -1.0
        else:
            pct_change = (a - b) / b
            flagged = abs(pct_change) > threshold
            reason = f"{'rose' if pct_change > 0 else 'fell'} {abs(pct_change):.0%}" if flagged else "within threshold"
        rows.append({"metric": metric, "before": b, "after": a, "pct_change": pct_change,
                    "flagged": flagged, "reason": reason})
    return rows


def render(before_state: dict, after_state: dict, rows: list[dict], threshold: float) -> str:
    lines = ["# Graph content diff", "",
             f"Before: `{before_state.get('tenant', '?')}` recorded {before_state.get('recorded_at', '?')} "
             f"({before_state.get('source', 'source not recorded')})",
             f"After:  `{after_state.get('tenant', '?')}` recorded {after_state.get('recorded_at', '?')} "
             f"({after_state.get('source', 'source not recorded')})",
             f"Threshold: {threshold:.0%}", "",
             "| metric | before | after | change | flag |", "|---|---|---|---|---|"]
    for row in rows:
        change = "n/a" if row["pct_change"] is None else f"{row['pct_change']:+.0%}"
        flag = f"**flagged — {row['reason']}**" if row["flagged"] else row["reason"]
        lines.append(f"| {row['metric']} | {row['before']} | {row['after']} | {change} | {flag} |")
    n_flagged = sum(row["flagged"] for row in rows)
    lines += ["", f"{n_flagged} of {len(rows)} metrics flagged." if n_flagged else "No metric flagged.",
             "", "A flag is a warning to look at, not an automatic defect: a bigger corpus moves these "
             "numbers too. Nothing here blocks a release by itself."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("before", type=Path, help="the earlier graph_state.json")
    parser.add_argument("after", type=Path, help="the later graph_state.json")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"share of change that triggers a flag (default {DEFAULT_THRESHOLD:.0%})")
    parser.add_argument("--allow-tenant-mismatch", action="store_true",
                        help="compare snapshots from different tenants (off by default: comparing across "
                             "tenants is rarely what 'release-to-release' means)")
    parser.add_argument("--fail-on-flag", action="store_true",
                        help="exit 1 if anything is flagged (default: always exit 0, a flag is informational)")
    parser.add_argument("--out", type=Path, default=None, help="write the report to this file too")
    args = parser.parse_args(argv)

    before_state, after_state = load_state(args.before), load_state(args.after)
    before_tenant, after_tenant = before_state.get("tenant"), after_state.get("tenant")
    if before_tenant and after_tenant and before_tenant != after_tenant and not args.allow_tenant_mismatch:
        raise SystemExit(f"tenant mismatch: {before_tenant!r} vs {after_tenant!r} "
                         f"(pass --allow-tenant-mismatch to compare anyway)")

    rows = diff_counts(before_state["counts"], after_state["counts"], args.threshold)
    text = render(before_state, after_state, rows, args.threshold)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    if args.fail_on_flag and any(row["flagged"] for row in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
