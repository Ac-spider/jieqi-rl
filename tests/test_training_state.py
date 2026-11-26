import json
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import jieqi_rl.train as training


def test_both_actors_exclude_padded_actions_and_preserve_ppo_log_probability(monkeypatch):
    runtime = training.Runtime(torch.device("cpu"), rank=0, world_size=1, bf16=False)
    model = training.PolicyValueNet(training.ModelConfig.small())
    actor = training.Actor(model, runtime, batch_size=2)
    with training.Game(7) as game:
        view = game.observe()
    rows = [replace(view, legal_actions=view.legal_actions[:count]) for count in (1, 4)]
    monkeypatch.setattr(torch.distributions.Categorical, "sample", lambda self: torch.tensor([3, 0]))
    decisions = actor.sample(rows)
    opponent_moves = actor.act(rows)
    _, _, inputs = next(actor._chunks(rows))
    with torch.inference_mode():
        logits, _ = model(inputs, packed_policy=True)
    for index, (observation, decision, opponent_move) in enumerate(zip(rows, decisions, opponent_moves, strict=True)):
        assert opponent_move in observation.legal_actions
        slot = observation.legal_actions.index(decision.action)
        log_prob = logits[index, slot] - logits[index, :len(observation.legal_actions)].logsumexp(0)
        assert decision.log_prob == pytest.approx(log_prob.item())


def test_packed_sampler_respects_policy_odds_and_reports_nonfinite_legal_scores():
    with torch.random.fork_rng():
        torch.manual_seed(37)
        logits = torch.tensor([0, math.log(3), 1000.0]).expand(6000, -1)
        _, slots = training.sample_legal_slots(logits, torch.tensor([True, True, False]).expand_as(logits))
    assert slots.max() == 1
    assert (slots == 1).float().mean().item() == pytest.approx(.75, abs=.025)

    logits = torch.tensor([[0.0, float("nan")], [1.0, float("nan")], [0.0, 0.0]])
    legal = torch.tensor([[True, True], [True, False], [False, False]])
    _, checked = training.sample_legal_slots(logits, legal)
    assert checked.tolist() == [-1, 0, -1]
    with pytest.raises(FloatingPointError, match="invalid packed policy sample"):
        training.action_at_slot(SimpleNamespace(legal_actions=[3]), -1)


def test_collection_refills_short_games_and_uses_every_scheduled_result(monkeypatch):
    lengths = [1, 3, 1, 2]
    opened = []
    batches = []

    class FixtureGame:
        truth = "." * 90
        outcome = None
        turn = 0
        no_capture_plies = 0
        position_occurrences = 1

        def __init__(self, _seed):
            self.id = len(opened)
            opened.append(self.id)
            self.left = lengths[self.id]

        def observe(self):
            return self

        def step(self, _action):
            self.left -= 1
            self.turn = 1 - self.turn
            if not self.left:
                self.outcome = 0

        def close(self):
            assert self.left == 0

    class FixtureActor:
        def __init__(self, *_args):
            self.policy_statistics = torch.zeros(len(training.POLICY_PHASES), len(training.POLICY_TOTALS))

        def sample(self, observations, _reward):
            batches.append([observation.id for observation in observations])
            return [training.Decision(None, 0, 0, 0) for _ in observations]

    monkeypatch.setattr(training, "Game", FixtureGame)
    monkeypatch.setattr(training, "Actor", FixtureActor)
    args = SimpleNamespace(seed=1, inference_batch=2, games_per_rank=4, active_games_per_rank=2,
                           prioritized=False, search_start=21, search_fraction=0., older_fraction=0.,
                           recent_fraction=0., gae_lambda=.98, search_targets_per_rank=0)
    samples, _, stats = training.collect(
        None, training.ModelConfig.small(), [], None, args, SimpleNamespace(rank=0), 1, training.RewardConfig(),
    )
    assert batches == [[0, 1], [1, 2], [1, 3], [3]]
    assert len(samples) == sum(lengths) and {sample.result for sample in samples} == {0}
    assert dict(zip(training.STATS, stats, strict=True))["self_play_games"] == 4


def test_legacy_adam_slots_continue_and_rules_head_starts_with_fresh_slots():
    model = training.PolicyValueNet(training.ModelConfig.small())
    old_parameters = [param for name, param in model.named_parameters() if not name.startswith("outcome.")]
    old_optimizer = torch.optim.AdamW(old_parameters, lr=1e-4)
    first = old_parameters[0]
    first.sum().backward()
    old_optimizer.step()
    old = old_optimizer.state_dict()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    training.restore_optimizer(optimizer, old, model, had_outcome=False)
    assert optimizer.state[first]["step"].item() == 1
    torch.testing.assert_close(optimizer.state[first]["exp_avg"], old["state"][0]["exp_avg"])
    outcome_parameter = next(model.outcome.parameters())
    assert outcome_parameter not in optimizer.state
    optimizer.zero_grad()
    (first.sum() + outcome_parameter.sum()).backward()
    optimizer.step()
    assert optimizer.state[first]["step"].item() == 2
    assert optimizer.state[outcome_parameter]["step"].item() == 1


def test_action_q_migration_preserves_existing_adam_moments():
    previous = training.PolicyValueNet(training.ModelConfig.small())
    optimizer = torch.optim.AdamW(previous.parameters())
    first = next(previous.parameters())
    first.square().mean().backward()
    optimizer.step()

    model = training.PolicyValueNet(replace(previous.config, action_q_width=8))
    assert training.load_policy_state(model, previous.state_dict())
    restored = torch.optim.AdamW(model.parameters())
    training.restore_optimizer(restored, optimizer.state_dict(), model, True, had_action_q=False)
    new_first = next(model.parameters())
    torch.testing.assert_close(restored.state[new_first]["exp_avg"], optimizer.state[first]["exp_avg"])
    assert restored.state[new_first]["step"].item() == 1
    assert all(parameter not in restored.state for parameter in model.action_q.parameters())


@pytest.mark.parametrize(("old_q", "old_aux"), [(True, False), (False, True), (False, False)])
def test_adam_migration_retains_old_head_moments_when_optional_heads_are_added(old_q, old_aux):
    base = training.ModelConfig.small()
    previous = training.PolicyValueNet(replace(base, action_q_width=8 if old_q else 0, critic_aux=old_aux))
    old_optimizer = torch.optim.AdamW(previous.parameters())
    weight = {name: parameter for name, parameter in previous.named_parameters()}
    sum((index + 1) * parameter.sum() for index, parameter in enumerate(weight.values())).backward()
    old_optimizer.step()

    model = training.PolicyValueNet(replace(base, action_q_width=8, critic_aux=True))
    training.load_policy_state(model, previous.state_dict())
    restored = torch.optim.AdamW(model.parameters())
    training.restore_optimizer(restored, old_optimizer.state_dict(), model, True, had_action_q=old_q,
                               had_critic_aux=old_aux)
    for name, parameter in model.named_parameters():
        if name in weight:
            expected = old_optimizer.state[weight[name]]
            assert restored.state[parameter]["step"].item() == 1
            torch.testing.assert_close(restored.state[parameter]["exp_avg"], expected["exp_avg"])
            torch.testing.assert_close(restored.state[parameter]["exp_avg_sq"], expected["exp_avg_sq"])
        else:
            assert parameter not in restored.state


def test_critic_aux_labels_and_losses_exclude_missing_history_and_padding():
    tactical = torch.tensor([[1., 0., 0.], [1., 1., 1.], [0., 1., 1.]])
    tactical_mask = torch.tensor([[True, False, True], [True, True, True], [False, False, False]])
    material = torch.tensor([[1., -.5], [1., 1.], [0., 0.]])
    material_mask = torch.tensor([[True, True], [True, True], [False, False]])
    policy_only = torch.tensor([False, True, False])
    batch = SimpleNamespace(
        advantages=torch.zeros(3), tactical_targets=tactical, tactical_mask=tactical_mask,
        material_targets=material, material_mask=material_mask, policy_only=policy_only,
    )
    assert training.critic_aux_statistics(batch) == [1., 0., 1., 1., 0., 0., 1., 1.]

    tactics = torch.tensor([[0., float("nan"), 0.], [8., 8., 8.], [0., 0., 0.]], requires_grad=True)
    material_prediction = torch.tensor([[0., 1.], [0., 0.], [3., 3.]], requires_grad=True)
    tactical_loss = training.critic_aux_loss(tactics, tactical, tactical_mask, policy_only, 2, tactical=True)
    material_loss = training.critic_aux_loss(
        material_prediction, material, material_mask, policy_only, 2, tactical=False,
    )
    assert tactical_loss.item() == pytest.approx(2 * math.log(2))
    assert material_loss.item() == pytest.approx(1.5)
    (tactical_loss + material_loss).backward()
    torch.testing.assert_close(tactics.grad, torch.tensor([[-.5, 0., .5], [0., 0., 0.], [0., 0., 0.]]))
    torch.testing.assert_close(material_prediction.grad, torch.tensor([[-1., 1.], [0., 0.], [0., 0.]]))

    predictions = torch.ones(1, 3, requires_grad=True)
    training.critic_aux_loss(predictions, None, None, None, 0, tactical=True).backward()
    torch.testing.assert_close(predictions.grad, torch.zeros_like(predictions))


def test_optimizer_trains_auxiliary_heads_alongside_action_q_on_current_rows_only():
    from jieqi_rl.critic_labels import CriticAuxTarget
    from jieqi_rl.ppo import ActionQTarget, SearchTarget

    runtime = training.Runtime(torch.device("cpu"), 0, 1, False)
    model = training.PolicyValueNet(replace(training.ModelConfig.small(), action_q_width=8, critic_aux=True))
    with training.Game(13) as game:
        view = game.observe()
    decision = training.Decision(
        training.encode_observation(view), view.legal_actions[0], 0., 0.,
        search_target=SearchTarget((0,), (1.,), 1.), action_q_target=ActionQTarget((0,), (.5,), (2,)),
    )
    labels = CriticAuxTarget((1., None, 0.), (1., -.5))
    current, = training.alphazero_episode_samples([decision], result=1, critic_aux=[labels])
    args = SimpleNamespace(batch=2, epochs=1, grad_norm=1.0, algorithm="alphazero", az_q_weight=.05,
                           az_outcome_weight=1., az_tactical_weight=.05, az_material_weight=.05)
    stats = training.optimize(model, torch.optim.SGD(model.parameters(), lr=0),
                              [current, replace(current, policy_only=True)], args, runtime)
    assert stats["critic_tactical_loss"] == pytest.approx(math.log(2))
    assert stats["critic_material_loss"] == pytest.approx(.3125)
    assert stats["critic_tactical_labels_by_output"] == [1, 0, 1]
    assert stats["critic_material_labels_by_output"] == [1, 1]
    assert stats["critic_tactical_positive_rates"] == [1., None, 0.]
    assert stats["action_q_rows"] == 1


def test_mapped_optimizer_restore_releases_cpu_step_and_tensor_storage(tmp_path):
    model = training.PolicyValueNet(training.ModelConfig.small())
    optimizer = torch.optim.AdamW(model.parameters())
    first = next(model.parameters())
    first.square().sum().backward()
    optimizer.step()
    path = tmp_path / "last.pt"
    torch.save(optimizer.state_dict(), path)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)

    restored = torch.optim.AdamW(model.parameters())
    training.restore_optimizer(restored, state, model, had_outcome=True, mapped_checkpoint=True)
    for key, restored_value in restored.state[first].items():
        mapped_value = state["state"][0][key]
        torch.testing.assert_close(restored_value, mapped_value)
        assert restored_value.data_ptr() != mapped_value.data_ptr()
    del mapped_value, state
    training.atomic_save({"completed": True}, path)
    assert torch.load(path, weights_only=True) == {"completed": True}


def test_league_actor_uses_utility_for_gae_and_rules_value_for_search():
    from jieqi_rl.game import Game

    class DifferentValueHeads(torch.nn.Module):
        def forward(self, batch, *, include_outcome=False, packed_policy=False, value_only=False):
            assert packed_policy or value_only
            logits = torch.zeros_like(batch.legal_actions, dtype=torch.float32)
            utility = torch.tensor([[5.0, 0, 0]])
            outcome = torch.tensor([[0.0, 0, 5.0]])
            if value_only:
                return outcome
            return (logits, utility, outcome) if include_outcome else (logits, utility)

    runtime = training.Runtime(torch.device("cpu"), rank=0, world_size=1, bf16=False)
    actor = training.Actor(DifferentValueHeads(), runtime, batch_size=1)
    with Game(17) as game:
        observation = game.observe()
    decision, = actor.sample([observation])
    _, values = actor.search_predictions([observation])
    no_logits, leaf_values = actor.search_predictions([observation], policy=False)
    assert decision.action in observation.legal_actions
    assert decision.value > 0.9
    assert values[0] < -0.9
    assert no_logits is None
    assert leaf_values[0] == values[0]


def test_frozen_opponent_cache_reuses_identities_and_evicts_old_inactive_entries(tmp_path, monkeypatch):
    runtime = training.Runtime(torch.device("cpu"), rank=0, world_size=1, bf16=False)
    config = training.ModelConfig.small()
    model = training.PolicyValueNet(config)
    snapshots = [training.Snapshot(index) for index in (1, 2, 3)]
    for snapshot in snapshots:
        with torch.no_grad():
            model.value[-1].bias.fill_(snapshot.iteration)
        state = model.state_dict()
        if snapshot.iteration == 1:
            state = {key: value for key, value in state.items() if not key.startswith("outcome.")}
        torch.save({"model": state}, tmp_path / snapshot.filename)

    loads = []
    load = torch.load

    def recording_load(path, **options):
        assert options == {"map_location": "cpu", "weights_only": True, "mmap": True}
        loads.append(path.name)
        return load(path, **options)

    monkeypatch.setattr(torch, "load", recording_load)
    cache = training.OpponentCache(2, config, tmp_path, runtime, 2)
    seed = torch.random.get_rng_state()
    first = cache.for_round(snapshots[:2])
    assert not first[1].has_rules_value and first[2].has_rules_value
    assert not first[1].actor.model.training
    assert all(not parameter.requires_grad for parameter in first[1].actor.model.parameters())
    cache.finish_round()
    assert cache.for_round([snapshots[1]])[2] is first[2]
    cache.finish_round()
    after_eviction = cache.for_round(snapshots[1:])
    assert after_eviction[2] is first[2]
    assert after_eviction[3].actor.model.value[-1].bias.tolist() == [3, 3, 3]
    cache.finish_round()
    legacy_again = cache.for_round([snapshots[0]])[1]
    assert legacy_again is not first[1] and not legacy_again.has_rules_value
    assert legacy_again.actor.model.value[-1].bias.tolist() == [1, 1, 1]
    cache.finish_round()
    assert len(cache._entries) == 2
    assert loads == [snapshot.filename for snapshot in (*snapshots, snapshots[0])]
    assert torch.equal(torch.random.get_rng_state(), seed)


def test_frozen_opponent_cache_keeps_both_required_models_alive_until_round_end(tmp_path):
    runtime = training.Runtime(torch.device("cpu"), rank=0, world_size=1, bf16=False)
    config = training.ModelConfig.small()
    snapshots = [training.Snapshot(index) for index in (1, 2)]
    for snapshot in snapshots:
        torch.save({"model": training.PolicyValueNet(config).state_dict()}, tmp_path / snapshot.filename)
    cache = training.OpponentCache(1, config, tmp_path, runtime, 1)
    first = cache.for_round(snapshots)
    assert len(first) == len(cache._entries) == 2
    cache.finish_round()
    assert list(cache._entries) == [2]
    assert cache.for_round([snapshots[1]])[2] is first[2]


def test_resume_after_first_snapshot_was_written_but_iteration_was_not_committed(tmp_path, monkeypatch):
    class Interrupted(Exception):
        pass

    write = training.atomic_save

    def write_then_interrupt(payload, path):
        write(payload, path)
        if path.name == "snapshot-000001.pt":
            raise Interrupted

    stats = dict.fromkeys(training.STATS, 0.0)
    stats.update(learner_decisions=1, plies=1, red_wins=1, self_play_games=1, utility_sum=1, utility_squares=1)
    monkeypatch.setattr(training, "collect", lambda *args, **kwargs: ([], {}, list(stats.values())))
    monkeypatch.setattr(training, "optimize", lambda *args, **kwargs: {})
    monkeypatch.setattr(training, "atomic_save", write_then_interrupt)
    args = ["--out", str(tmp_path), "--smoke-model", "--iterations", "1", "--snapshot-every", "1"]
    with pytest.raises(Interrupted):
        training.main(args)
    assert torch.load(tmp_path / "last.pt", weights_only=True)["iteration"] == 0
    assert (tmp_path / "snapshot-000001.pt").is_file()

    monkeypatch.setattr(training, "atomic_save", write)
    training.main([*args, "--resume"])
    saved = torch.load(tmp_path / "last.pt", weights_only=True)
    assert saved["iteration"] == 1
    assert [entry["iteration"] for entry in saved["league"]] == [1]


def test_league_training_runs_end_to_end_and_logs_every_iteration(tmp_path, capsys):
    """Self-play, a frozen snapshot, a search opponent, shaping and resume in one small run."""
    args = [
        "--out", str(tmp_path), "--smoke-model", "--games-per-rank", "3", "--batch", "128", "--epochs", "1",
        "--snapshot-every", "1", "--search-start", "2", "--search-fraction", "0.34", "--recent-fraction", "0.33",
        "--older-fraction", "0", "--search-candidates", "2", "--search-worlds", "2",
        "--shaping", "0.5", "--draw-margin", "1", "--material-iterations", "2", "--draw-reward", "-0.05",
        "--seed", "3",
    ]
    training.main([*args, "--iterations", "1"])
    # Resume with no reward flags, inheriting every setting from the checkpoint.
    training.main([
        "--out", str(tmp_path), "--iterations", "3", "--resume", "--seed", "3",
        "--games-per-rank", "3", "--batch", "128", "--epochs", "1", "--snapshot-every", "1",
        "--opponent-cache-size", "2", "--checkpoint-mmap",
        "--search-start", "2", "--search-fraction", "0.34", "--recent-fraction", "0.33",
        "--older-fraction", "0", "--search-candidates", "2", "--search-worlds", "2",
    ])
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    logged = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert printed == logged
    assert [entry["iteration"] for entry in logged] == [1, 2, 3]
    assert [entry["shaping"] for entry in logged] == pytest.approx([0.5, 0.25, 0.0])
    assert [entry["draw_margin"] for entry in logged] == pytest.approx([1.0, 0.5, 0.0])
    expected_reward = dict(shaping=0.5, draw_margin=1.0, draw_reward=-0.05, material_iterations=2)
    for entry in logged:
        assert entry["draw_reward"] == -0.05
        assert entry["reward_settings"] == expected_reward
        assert entry["optimizer_settings"]["nominal_global_batch"] == 128
        assert (entry["mean_draw_lead"] is None) == (entry["draws"] == 0)
        assert entry["games"] == 3 == entry["red_wins"] + entry["draws"] + entry["black_wins"]
        assert entry["games"] == (
            entry["self_play_games"] + entry["historical_opponent_games"] + entry["search_opponent_games"]
        )
        assert entry["learner_decisions"] >= entry["plies"] / 2 - entry["games"]
        assert entry["optimizer_steps"] >= 1
        assert entry["optimizer_samples"] >= entry["optimizer_steps"]
        assert entry["sampling_seconds"] == entry["sampling_seconds_mean"] == entry["sampling_seconds_min"]
        assert entry["iteration_seconds"] >= entry["sampling_seconds"] + entry["optimizer_seconds"]
        assert entry["plies_per_second"] == pytest.approx(entry["plies"] / entry["iteration_seconds"])
        for prefix in ("search", "historical"):
            assert sum(entry[f"{prefix}_opponent_{result}"] for result in ("wins", "draws", "losses")) == (
                entry[f"{prefix}_opponent_games"]
            )
        for name in ("policy_loss", "value_loss", "entropy", "kl", "clip_fraction", "grad_norm", "mean_game_plies",
                     "value_residual_mean"):
            assert math.isfinite(entry[name])
    assert logged[0]["self_play_games"] == 3  # No snapshot exists before the first one is saved.
    assert sum(entry["historical_opponent_games"] + entry["search_opponent_games"] for entry in logged[1:]) > 0
    saved = torch.load(tmp_path / "last.pt", weights_only=True)
    assert saved["iteration"] == 3
    assert [entry["iteration"] for entry in saved["league"]] == [1, 2, 3]
    assert saved["reward_settings"] == expected_reward


def test_legacy_resume_uses_strict_reward_except_explicit_override(tmp_path, monkeypatch):
    stats = dict.fromkeys(training.STATS, 0.0)
    stats.update(learner_decisions=1, plies=1, red_wins=1, self_play_games=1, utility_sum=1, utility_squares=1)
    observed_rewards = []

    def collect(*args, **kwargs):
        observed_rewards.append(args[-1])
        return [], {}, list(stats.values())

    monkeypatch.setattr(training, "collect", collect)
    monkeypatch.setattr(training, "optimize", lambda *args, **kwargs: {})
    args = ["--out", str(tmp_path), "--smoke-model"]
    training.main([*args, "--iterations", "1"])
    path = tmp_path / "last.pt"
    state = torch.load(path, weights_only=True)
    del state["reward_settings"]
    torch.save(state, path)

    training.main([*args, "--resume", "--iterations", "2", "--draw-reward", "-0.1"])
    training.main([*args, "--resume", "--iterations", "3", "--draw-reward", "0", "--shaping", "0.5"])
    assert observed_rewards[1:] == [
        training.RewardConfig(draw=-0.1),
        training.RewardConfig(shaping=0.5),
    ]
    saved = torch.load(path, weights_only=True)
    assert saved["reward_settings"] == dict(shaping=0.5, draw_margin=0, draw_reward=0, material_iterations=0)


def test_timing_rates_use_slowest_rank_for_each_phase():
    summary = training.summarize_timings([(2.0, 5.0, 8.0), (4.0, 3.0, 10.0)], 240, 120)
    assert summary == dict(
        sampling_seconds=4.0, sampling_seconds_min=2.0, sampling_seconds_mean=3.0, optimizer_seconds=5.0,
        iteration_seconds=10.0, sampling_plies_per_second=60.0, sampling_learner_decisions_per_second=30.0,
        plies_per_second=24.0, learner_decisions_per_second=12.0,
    )


def test_balanced_optimizer_batches_preserve_every_sample_without_a_one_sample_tail():
    local_sizes = [1025, 1000, 983, 3]
    bounds, counts = training.balanced_optimizer_batches(local_sizes, 128)
    assert len(counts) == 9
    assert sum(counts) == sum(local_sizes)
    assert max(counts) - min(counts) <= len(local_sizes)
    assert min(counts) > 330
    for size, cuts in zip(local_sizes, bounds, strict=True):
        assert cuts[0] == 0 and cuts[-1] == size
        slices = [range(start, end) for start, end in zip(cuts, cuts[1:])]
        assert [sample for part in slices for sample in part] == list(range(size))
        assert max(map(len, slices)) <= 128


class FixedPolicyForBatchTest(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(2))

    def forward(self, batch, **options):
        size = batch.legal_actions.shape[0]
        policy = self.logits.expand(size, -1)
        value = (self.logits[:1] * 0).expand(size, 3)
        return policy, value, value


def test_optimizer_minimum_only_records_executed_batches_after_ppo_kl_stop():
    runtime = training.Runtime(torch.device("cpu"), 0, 1, False)
    model = FixedPolicyForBatchTest()
    with training.Game(13) as game:
        view = game.observe()
    view = replace(view, legal_actions=view.legal_actions[:2])
    decision = training.Decision(training.encode_observation(view), view.legal_actions[0], 0.0, 0.0)
    samples = training.episode_samples([decision] * 7, (0., 1., 0.), .95, result=0)
    args = SimpleNamespace(batch=4, epochs=2, grad_norm=1.0, algorithm="ppo", target_kl=0.01,
                           clip=0.2, value_weight=.5, outcome_weight=1., entropy=0.01)
    metrics = training.optimize(model, torch.optim.SGD(model.parameters(), lr=0), samples, args, runtime)
    assert metrics["optimizer_steps"] == 1
    assert metrics["optimizer_samples"] == 4
    assert metrics["min_optimizer_batch"] == 4


def test_optimizer_alphazero_kl_uses_the_same_weight_as_historical_policy_loss():
    from jieqi_rl.ppo import SearchTarget

    runtime = training.Runtime(torch.device("cpu"), 0, 1, False)
    model = FixedPolicyForBatchTest()
    with training.Game(13) as game:
        view = game.observe()
    view = replace(view, legal_actions=view.legal_actions[:2])
    decision = training.Decision(training.encode_observation(view), view.legal_actions[0], 0.0, 0.0,
                                 search_target=SearchTarget((0,), (1.,), 1.))
    current, = training.alphazero_episode_samples([decision], result=0)
    args = SimpleNamespace(batch=2, epochs=2, grad_norm=1.0, algorithm="alphazero", az_q_weight=0.,
                           az_outcome_weight=1.)
    metrics = training.optimize(model, torch.optim.SGD(model.parameters(), lr=0),
                                [current, replace(current, policy_only=True)], args, runtime)
    assert metrics["optimizer_samples"] == 4
    assert metrics["kl"] is None
    assert metrics["az_target_kl"] == pytest.approx((1.0 + 0.25) * math.log(2) / 2)
    assert metrics["az_target_kl"] == pytest.approx(metrics["policy_loss"])


def test_explained_variance_removes_mean_residual():
    stats = dict.fromkeys(training.STATS, 0.0)
    # Outcomes are -1 and +1, and both predictions underestimate the outcome by 0.5.
    stats.update(learner_decisions=2, plies=2, red_wins=1, utility_squares=2.0,
                 residual_sum=1.0, residual_squares=0.5)
    summary = training.summarize(stats, [0, 0, 0])
    assert summary["value_explained_variance"] == pytest.approx(1.0)
    assert summary["value_residual_mean"] == pytest.approx(0.5)


def test_alphazero_migration_resets_adam_once_and_requires_matching_resume(tmp_path, monkeypatch):
    stats = dict.fromkeys(training.STATS, 0.0)
    stats.update(learner_decisions=1, plies=1, red_wins=1, self_play_games=1)
    monkeypatch.setattr(training, "collect", lambda *a, **kw: ([], {}, list(stats.values())))
    seen = []

    def optimize(model, optimizer, samples, args, runtime, **kwargs):
        parameter = next(model.parameters())
        state = optimizer.state.get(parameter)
        seen.append((args.algorithm, None if not state else state["step"].item(),
                     all(weight.requires_grad for weight in model.value.parameters())))
        parameter.square().mean().backward()
        optimizer.step()
        return {}

    monkeypatch.setattr(training, "optimize", optimize)
    base = ["--out", str(tmp_path), "--smoke-model"]
    training.main([*base, "--iterations", "1"])
    az = [*base, "--resume", "--algorithm", "alphazero"]
    with pytest.raises(ValueError, match="Checkpoint uses ppo"):
        training.main([*az, "--iterations", "2"])
    training.main([*az, "--warm-start-ppo", "--iterations", "2"])
    training.main([*az, "--iterations", "3"])
    with pytest.raises(ValueError, match="Checkpoint uses alphazero"):
        training.main([*base, "--resume", "--iterations", "4"])
    assert seen == [("ppo", None, True), ("alphazero", None, False), ("alphazero", 1, False)]
    assert torch.load(tmp_path / "last.pt", weights_only=True)["iteration"] == 3


def test_learner_consumes_only_complete_actor_shards_for_its_current_version(tmp_path):
    from jieqi_rl.actor_shards import publish_shard
    from jieqi_rl.ppo import SearchTarget

    with training.Game(51) as game:
        view = game.observe()
        decision = training.Decision(training.encode_observation(view), view.legal_actions[0], 0., 0.,
                                     search_target=SearchTarget((0,), (1.,), 1.))
    external = training.alphazero_episode_samples([decision], result=1)
    counts = dict.fromkeys(training.STATS, 0.)
    counts.update(learner_decisions=1., plies=1., red_wins=1., historical_opponent_games=1., rollout_seconds_search=55.)
    for version in (25, 26, 27):
        assert publish_shard(tmp_path, version, 10000, external, {20: [1, 0, 0]}, list(counts.values()))
    runtime = training.Runtime(torch.device("cpu"), 0, 1, False)
    local, scores, stats = [], {20: [0, 0, 0]}, [0.] * len(training.STATS)
    training.include_actor_shards(tmp_path, 26, local, scores, stats, runtime)
    assert len(local) == 1 and local[0].result == 1 and scores == {20: [1, 0, 0]}
    by_name = dict(zip(training.STATS, stats, strict=True))
    assert by_name["external_actor_shards"] == by_name["external_actor_games"] == by_name["external_actor_decisions"] == 1
    assert by_name["learner_decisions"] == by_name["red_wins"] == 1
    assert by_name["rollout_seconds_search"] == 0
