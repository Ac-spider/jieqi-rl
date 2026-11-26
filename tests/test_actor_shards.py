from concurrent.futures import ThreadPoolExecutor
from shutil import copyfile
from threading import Barrier

import numpy as np
import pytest

from jieqi_rl.actor_shards import load_shard, prune_actor_shards, publish_shard, ready_shards
from jieqi_rl.critic_labels import CriticAuxTarget
from jieqi_rl.model import EVENT_BYTES, GLOBAL_FEATURES, HISTORY_LENGTH, SQUARES, EncodedObservation
from jieqi_rl.ppo import ActionQTarget, Decision, Sample, SearchTarget


def sample(index, *, history=0, search=None, log_probs=None):
    history = np.full((history, EVENT_BYTES), 0, dtype=np.uint8)
    history[:, 0] = index
    history[:, 1] = index + 1
    encoded = EncodedObservation(
        np.full(SQUARES, index, dtype=np.uint8),
        np.full(GLOBAL_FEATURES, index / 8, dtype=np.float32),
        history, bool(index % 2), np.array([index * 90 + i for i in range(1, index + 2)], dtype=np.int16),
    )
    decision = Decision(encoded, int(encoded.legal_actions[-1]), -0.2, index / 4, -0.3, log_probs, search)
    result = index % 3 - 1
    target = tuple(float(kind == (1 - result)) for kind in range(3))
    return Sample(decision, index / 2, target, result)


def assert_sample_equal(actual, expected):
    assert (actual.advantage, actual.target, actual.result) == (expected.advantage, expected.target, expected.result)
    left, right = actual.decision, expected.decision
    assert (left.action, left.log_prob, left.value, left.potential, left.outcome_log_probs, left.search_target) == (
        right.action, right.log_prob, right.value, right.potential, right.outcome_log_probs, right.search_target,
    )
    assert left.encoded.black_to_move == right.encoded.black_to_move
    for field in ("board", "global_features", "history", "legal_actions"):
        np.testing.assert_array_equal(getattr(left.encoded, field), getattr(right.encoded, field), strict=True)


def test_actor_shard_roundtrip_preserves_observation_alignment_and_metadata(tmp_path):
    items = [
        sample(1, search=SearchTarget((1, 0), (0.625, 0.375), 0.75), log_probs=(-1.1, -1.2, -1.05)),
        sample(2, history=HISTORY_LENGTH),
        sample(3, history=2, search=SearchTarget((3,), (1.0,), 0.0)),
    ]
    assert ready_shards(tmp_path / "missing", 4) == []
    assert publish_shard(tmp_path, 4, 11, items, {2: [2, 1, 4], 7: [0, 0, 1]}, [1, 2.34, -5])
    actual, scores, stats = load_shard(tmp_path, 4, 11)
    assert len(actual) == len(items)
    for row, expected in zip(actual, items, strict=True):
        assert_sample_equal(row, expected)
    assert scores == {2: [2, 1, 4], 7: [0, 0, 1]}
    assert stats == [1.0, 2.34, -5.0]
    assert ready_shards(tmp_path, 4) == [11]
    assert ready_shards(tmp_path, 5) == []


def test_critic_shard_preserves_masks_and_legacy_shard_leaves_them_unknown(tmp_path):
    items = [sample(1), sample(2), sample(3)]
    assert publish_shard(tmp_path, 3, 0, items, {}, [1])
    legacy, _, _ = load_shard(tmp_path, 3, 0)
    assert all(row.critic_aux is None for row in legacy)
    items[0].critic_aux = CriticAuxTarget((0, 1, 0), (0.3, None))
    items[2].critic_aux = CriticAuxTarget((1, None, 0), (None, None))
    items[0].decision.action_q_target = ActionQTarget((1,), (0.4,), (6,))
    assert publish_shard(tmp_path, 3, 1, items, {}, [1])
    actual, _, _ = load_shard(tmp_path, 3, 1)
    for observed, expected in zip(actual, items, strict=True):
        assert_sample_equal(observed, expected)
        assert observed.critic_aux == expected.critic_aux
        assert observed.decision.action_q_target == expected.decision.action_q_target
    shard = tmp_path / "iteration-00000003-shard-00000001.npz"
    with np.load(shard, allow_pickle=False) as archive:
        arrays = dict(archive.items())
    arrays["critic_tactical"][0, 0] = 0.5
    with shard.open("wb") as handle:
        np.savez(handle, **arrays)
    with pytest.raises(ValueError, match="critic tactical targets"):
        load_shard(tmp_path, 3, 1)


def test_actors_never_overwrite_a_concurrent_publication(tmp_path, monkeypatch):
    import jieqi_rl.actor_shards as shards

    publish_link = shards.os.link
    done_writing = Barrier(2)

    def racing_link(temporary, destination):
        assert ready_shards(tmp_path, 5) == []
        done_writing.wait(timeout=5)
        publish_link(temporary, destination)

    monkeypatch.setattr(shards.os, "link", racing_link)
    outcomes = [sample(1), sample(2)]
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = [
            workers.submit(publish_shard, tmp_path, 5, 1, [item], {}, [index])
            for index, item in enumerate(outcomes)
        ]
    published = [result.result() for result in results]
    assert sum(published) == 1
    winner = published.index(True)
    assert ready_shards(tmp_path, 5) == [1]
    assert len(list(tmp_path.iterdir())) == 1
    assert not publish_shard(tmp_path, 5, 1, [sample(3)], {}, [42])
    loaded, _, stats = load_shard(tmp_path, 5, 1)
    assert_sample_equal(loaded[0], outcomes[winner])
    assert stats == [winner]


def test_shards_reject_mismatched_round_truncation_and_invalid_search_slots(tmp_path):
    assert publish_shard(tmp_path, 1, 0, [sample(1)], {}, [1])
    saved, = tmp_path.glob("*.npz")
    bad_round = tmp_path / saved.name.replace("iteration-00000001", "iteration-00000002")
    copyfile(saved, bad_round)
    with pytest.raises(ValueError, match="does not match"):
        load_shard(tmp_path, 2, 0)

    with np.load(saved, allow_pickle=False) as archive:
        arrays = dict(archive.items())
    arrays["legal_offsets"][-1] += 1
    with saved.open("wb") as handle:
        np.savez(handle, **arrays)
    with pytest.raises(ValueError, match="does not match offsets"):
        load_shard(tmp_path, 1, 0)

    illegal = sample(1, search=SearchTarget((10,), (1.0,), 1.0))
    with pytest.raises(ValueError, match="outside its legal slots"):
        publish_shard(tmp_path, 3, 0, [illegal], {}, [1])
    assert ready_shards(tmp_path, 3) == []


def test_pruning_only_removes_confirmed_canonical_shards(tmp_path):
    for iteration, shard_id in [(1, 2), (2, 3), (2, 1), (3, 0)]:
        assert publish_shard(tmp_path, iteration, shard_id, [sample(1)], {}, [1])
    assert ready_shards(tmp_path, 2) == [1, 3]
    ignored = [".iteration-00000001-shard-00000002.npz.tmp", "last.pt",
               "iteration-000000001-shard-00000009.npz"]
    for name in ignored:
        (tmp_path / name).touch()
    assert prune_actor_shards(tmp_path, 2) == 3
    assert prune_actor_shards(tmp_path, 2) == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted([
        *ignored, "iteration-00000003-shard-00000000.npz",
    ])


def test_actor_shards_keep_raw_q_targets_and_still_read_unannotated_legacy_shards(tmp_path):
    labeled, unlabeled = sample(2), sample(3)
    labeled.decision.action_q_target = ActionQTarget((2, 0), (0.125, -0.875), (7, 2))
    assert publish_shard(tmp_path, 2, 0, [labeled, unlabeled], {}, [3])
    assert publish_shard(tmp_path, 2, 1, [unlabeled], {}, [1])
    mixed, _, _ = load_shard(tmp_path, 2, 0)
    legacy, _, _ = load_shard(tmp_path, 2, 1)
    assert mixed[0].decision.action_q_target == labeled.decision.action_q_target
    assert mixed[1].decision.action_q_target is None and legacy[0].decision.action_q_target is None

    path = tmp_path / "iteration-00000002-shard-00000000.npz"
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive.items())
    arrays["action_q_visits"][0] = 0
    with path.open("wb") as stream:
        np.savez(stream, **arrays)
    with pytest.raises(ValueError, match="positive integer visits"):
        load_shard(tmp_path, 2, 0)

    unlabeled.policy_only = True
    with pytest.raises(ValueError, match="original collection samples"):
        publish_shard(tmp_path, 2, 2, [unlabeled], {}, [1])

