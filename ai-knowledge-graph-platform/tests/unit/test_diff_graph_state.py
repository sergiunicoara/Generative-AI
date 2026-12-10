"""Release-to-release content diff for the graph (offline: two JSON snapshots, no model, no database)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts import diff_graph_state as diff  # noqa: E402


def _state(tenant="aerospace", **counts) -> dict:
    return {"recorded_at": "2026-01-01T00:00:00+00:00", "tenant": tenant,
            "source": "test fixture", "counts": counts}


def _write(tmp_path: Path, name: str, state: dict) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(state), encoding="utf-8")
    return path


def _row(rows: list[dict], metric: str) -> dict:
    return next(row for row in rows if row["metric"] == metric)


def test_a_large_drop_is_flagged():
    rows = diff.diff_counts({"entities": 401}, {"entities": 200})
    row = _row(rows, "entities")
    assert row["flagged"] is True and row["pct_change"] == pytest.approx(-0.5013, abs=1e-3)
    assert "fell" in row["reason"]


def test_a_large_rise_is_flagged():
    rows = diff.diff_counts({"entities": 401}, {"entities": 900})
    row = _row(rows, "entities")
    assert row["flagged"] is True and row["pct_change"] == pytest.approx((900 - 401) / 401)
    assert "rose" in row["reason"]


def test_a_count_vanishing_to_zero_is_flagged_even_though_it_is_a_100_percent_drop():
    rows = diff.diff_counts({"relations_RELATES_TO": 34}, {"relations_RELATES_TO": 0})
    row = _row(rows, "relations_RELATES_TO")
    assert row["flagged"] is True and row["reason"] == "dropped to zero" and row["pct_change"] == -1.0


def test_an_ordinary_small_fluctuation_is_not_flagged():
    rows = diff.diff_counts({"entities": 401, "documents": 12}, {"entities": 410, "documents": 12})
    assert _row(rows, "entities")["flagged"] is False and _row(rows, "entities")["reason"] == "within threshold"
    assert _row(rows, "documents")["pct_change"] == 0.0 and _row(rows, "documents")["flagged"] is False


def test_the_threshold_is_configurable():
    rows = diff.diff_counts({"entities": 100}, {"entities": 115}, threshold=0.20)
    assert _row(rows, "entities")["flagged"] is False
    rows = diff.diff_counts({"entities": 100}, {"entities": 115}, threshold=0.10)
    assert _row(rows, "entities")["flagged"] is True


def test_a_metric_present_in_only_one_snapshot_is_flagged():
    rows = diff.diff_counts({"entities": 100, "communities": 15}, {"entities": 100})
    row = _row(rows, "communities")
    assert row["flagged"] is True and row["after"] is None and row["reason"] == "metric was dropped"
    new_rows = diff.diff_counts({"entities": 100}, {"entities": 100, "communities": 15})
    assert _row(new_rows, "communities")["reason"] == "metric is new"


def test_both_sides_zero_is_not_flagged():
    rows = diff.diff_counts({"relations_RELATES_TO": 0}, {"relations_RELATES_TO": 0})
    row = _row(rows, "relations_RELATES_TO")
    assert row["flagged"] is False and row["reason"] == "both zero" and row["pct_change"] is None


def test_a_new_nonzero_metric_from_zero_is_flagged():
    rows = diff.diff_counts({"relations_RELATES_TO": 0}, {"relations_RELATES_TO": 5})
    row = _row(rows, "relations_RELATES_TO")
    assert row["flagged"] is True and row["reason"] == "new nonzero metric" and row["pct_change"] is None


def test_load_state_rejects_a_file_without_counts(tmp_path):
    path = _write(tmp_path, "bad.json", {"tenant": "aerospace"})
    with pytest.raises(SystemExit, match="counts"):
        diff.load_state(path)


def test_render_shows_the_tenants_timestamps_and_a_flagged_row():
    before = _state(entities=401)
    after = _state(entities=100)
    rows = diff.diff_counts(before["counts"], after["counts"])
    text = diff.render(before, after, rows, 0.20)
    assert "aerospace" in text and "1 of 1 metrics flagged." in text and "**flagged" in text


def test_main_refuses_a_tenant_mismatch_unless_overridden(tmp_path, capsys):
    before = _write(tmp_path, "before.json", _state(tenant="aerospace", entities=401))
    after = _write(tmp_path, "after.json", _state(tenant="automotive", entities=401))
    with pytest.raises(SystemExit, match="tenant mismatch"):
        diff.main([str(before), str(after)])
    diff.main([str(before), str(after), "--allow-tenant-mismatch"])
    assert "automotive" in capsys.readouterr().out


def test_main_exit_code_is_zero_by_default_and_one_with_fail_on_flag(tmp_path):
    before = _write(tmp_path, "before.json", _state(entities=401))
    after = _write(tmp_path, "after.json", _state(entities=100))
    diff.main([str(before), str(after)])  # no SystemExit: a flag alone never fails the run
    with pytest.raises(SystemExit) as exc:
        diff.main([str(before), str(after), "--fail-on-flag"])
    assert exc.value.code == 1


def test_main_writes_the_report_to_out_when_given(tmp_path):
    before = _write(tmp_path, "before.json", _state(entities=401))
    after = _write(tmp_path, "after.json", _state(entities=410))
    out = tmp_path / "report.md"
    diff.main([str(before), str(after), "--out", str(out)])
    assert "# Graph content diff" in out.read_text(encoding="utf-8")


def test_the_committed_aerospace_snapshot_diffs_against_itself_with_nothing_flagged():
    """The one real snapshot in the repo, used as its own before/after: a no-op release looks clean."""
    state = diff.load_state(ROOT / "evals/ablation/aerospace-v2.3/graph_state.json")
    rows = diff.diff_counts(state["counts"], state["counts"])
    assert all(not row["flagged"] for row in rows) and len(rows) == len(state["counts"])
