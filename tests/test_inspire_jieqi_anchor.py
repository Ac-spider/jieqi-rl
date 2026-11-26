from pathlib import Path

import pytest

from scripts import inspire_jieqi_anchor as anchor


def _report(scores, reasons=None):
    reasons = reasons or ["terminal"] * len(scores)
    games = [dict(score=score, reason=reason, moves=[0] * 10) for score, reason in zip(scores, reasons, strict=True)]
    wins = dict(wins=sum(s == 1 for s in scores), draws=sum(s == 0.5 for s in scores),
                losses=sum(s == 0 for s in scores))
    return dict(games=games, summary=dict(wdl_a=wins, scheduled_pairs=len(scores) // 2))


def test_pending_snapshots_are_newest_first_on_the_cadence_and_skip_reported(tmp_path):
    for iteration in (600, 610, 615, 620, 630):
        (tmp_path / f"snapshot-{iteration:06d}.pt").write_bytes(b"x")
    (tmp_path / "snapshot-000640.pt.tmp").write_bytes(b"x")
    out = tmp_path / "anchor-eval"
    out.mkdir()
    (out / "iteration-000620.json").write_text("{}")
    pending = anchor.pending_snapshots(tmp_path, out, every=10, after=600)
    assert [iteration for iteration, _ in pending] == [630, 610]
    assert anchor.snapshot_iteration(Path("snapshot-000123.pt")) == 123
    assert anchor.snapshot_iteration(Path("snapshot-abc.pt")) is None


def test_shards_cover_every_pair_with_disjoint_fixed_seeds():
    plan = anchor.shard_plan(64, 8, 100)
    assert sum(pairs for pairs, _ in plan) == 64 and len({seed for _, seed in plan}) == 8
    assert anchor.shard_plan(64, 8, 100) == plan
    assert anchor.shard_plan(3, 8, 5) == [(1, 5), (1, 1014), (1, 2023)]


def test_merge_scores_complete_pairs_and_reports_an_interval_and_elo():
    parts = [_report([1, 1, 1, 0]), _report([0.5, 0.5, 1, 0], reasons=["terminal"] * 3 + ["timeout"])]
    merged = anchor.merge_reports(parts, iteration=630, anchor="anchor.pt", settings={}, seconds=1.0)
    # Complete pairs: (1,1)=1.0, (1,0)=0.5, (0.5,0.5)=0.5; the timed-out pair is excluded.
    assert merged["completed_pairs"] == 3
    assert merged["score"] == pytest.approx(2 / 3)
    assert merged["elo_vs_anchor"] == pytest.approx(120.4, abs=0.1)
    low, high = merged["score_bootstrap_95"]
    assert 0.5 <= low <= merged["score"] <= high <= 1.0
    assert merged["wdl"] == dict(wins=4, draws=2, losses=2)
