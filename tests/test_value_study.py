import json
from pathlib import Path

import numpy as np
import pytest

from scripts import value_study


def test_worker_cohort_keeps_worker_together_and_excludes_old_shards(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    for root in (first, second):
        for worker in range(4):
            directory = root / f"worker-{worker:03}"
            directory.mkdir(parents=True)
            for shard, minimum in enumerate((60_000, 59_999)):
                meta = dict(checkpoint_step_min=minimum, checkpoint_step_max=70_000)
                np.savez(directory / f"shard-{shard:06}.npz", meta=json.dumps(meta))
    args = value_study.parse_args(["--selfplay", str(first), str(second), "--min-checkpoint-step", "60000",
                                   "--prepare-cohort", str(tmp_path / "cohort.json")])
    cohort = value_study.cohort_paths(args)
    assert cohort == value_study.cohort_paths(args)
    assert cohort["data"]["found_shards"] == 16
    assert cohort["data"]["eligible_shards"] == 8
    membership = {}
    for split in ("train", "selection", "test"):
        for file in cohort[split]:
            path = Path(file)
            assert path.name == "shard-000000.npz"
            membership.setdefault(path.parent.name, set()).add(split)
    assert len(membership) == 4
    assert all(len(splits) == 1 for splits in membership.values())
    assert {len(cohort[name]) for name in ("train", "selection", "test")} == {2, 4}


def test_draw_calibration_obeys_feasible_mass_and_excludes_capped_outcomes(tmp_path):
    path = tmp_path / "worker-001" / "shard-000000.npz"
    path.parent.mkdir()
    np.savez(path, game=np.arange(6), game_capped=np.array([False] * 4 + [True] * 2),
             root_value=np.full(6, 0.5), result=np.array([0, 1, 1, -1, 0, 0]), full=np.zeros(6, dtype=bool),
             ply=np.zeros(6, dtype=np.int16))
    fit = value_study.fit_draw_fractions([path], 1, 1)
    assert fit["positions"][0][0] == 4
    # The uncapped draw rate is 1/4. The feasible draw mass at |v|=.5 is 1/2.
    np.testing.assert_allclose(fit["draw_fractions"][0][0], 0.5, atol=1e-8)


def test_confirmation_requires_a_prepared_cohort(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        value_study.parse_args(["--selfplay", str(tmp_path), "--out", "out", "--init", "init.pt",
                                "--eval-checkpoint", "selected.pt"])
    assert exc.value.code == 2
    assert "--eval-checkpoint requires --cohort" in capsys.readouterr().err


def test_imported_cohort_rejects_worker_directory_aliases(tmp_path, monkeypatch):
    train = tmp_path / "worker-001" / "shard-000000.npz"
    selection = tmp_path / "worker-002" / "shard-000000.npz"
    test_alias = tmp_path / "worker-003" / "shard-000001.npz"
    manifest = tmp_path / "cohort.json"
    manifest.write_text(json.dumps(dict(train=[str(train)], selection=[str(selection)], test=[str(test_alias)])),
                        encoding="utf-8")
    real_resolve = type(tmp_path).resolve

    def resolve(path, *args, **kwargs):
        if path == test_alias:
            return train.parent / path.name
        if path == test_alias.parent:
            return train.parent
        return real_resolve(path, *args, **kwargs)

    monkeypatch.setattr(type(tmp_path), "resolve", resolve)
    out = tmp_path / "out"
    args = value_study.parse_args(["--cohort", str(manifest), "--out", str(out), "--init", "init.pt"])
    with pytest.raises(ValueError, match="disjoint sets"):
        value_study.run(args)
    assert not out.exists()


def test_imported_cohort_loads_each_aliased_shard_once(tmp_path, monkeypatch):
    train = tmp_path / "worker-001" / "shard-000000.npz"
    selection = tmp_path / "worker-002" / "shard-000000.npz"
    alias = tmp_path / "worker-003" / selection.name
    test = tmp_path / "worker-004" / "shard-000000.npz"
    manifest = tmp_path / "cohort.json"
    manifest.write_text(json.dumps(dict(train=[str(train)], selection=[str(selection), str(alias)], test=[str(test)])),
                        encoding="utf-8")
    real_resolve = type(tmp_path).resolve
    monkeypatch.setattr(type(tmp_path), "resolve",
                        lambda path, *a, **kw: selection if path == alias else real_resolve(path, *a, **kw))
    monkeypatch.setattr(value_study, "_jqe_paths", lambda args: ([], []))

    def validate(paths, positions, batch):
        assert paths == [selection]
        raise ValueError("validation paths verified")

    monkeypatch.setattr(value_study.learner, "SelfplayValidation", validate)
    args = value_study.parse_args(["--cohort", str(manifest), "--out", str(tmp_path / "out"),
                                  "--init", "init.pt", "--device", "cpu"])
    with pytest.raises(ValueError, match="validation paths verified"):
        value_study.run(args)


def test_study_reads_distill_manifest_with_relative_data_roots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("data")
    worker = root / "worker-001"
    worker.mkdir(parents=True)
    shards = [worker / f"shard-{i:06}.npz" for i in range(3)]
    for path in shards:
        path.touch()
    heldout, *train = value_study.distill.list_shards([root], validation=False)
    assert train
    manifest = Path("run") / "validation-shards.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps([str(heldout)]), encoding="utf-8")
    args = value_study.parse_args(["--selfplay", "selfplay", "--out", "study", "--init", "init.pt",
                                  "--jqe", str(root), "--jqe-val", str(manifest)])
    assert value_study._jqe_paths(args) == (train, [heldout])
