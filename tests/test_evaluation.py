"""Arena regressions for UCI privacy, process faults and paired reporting."""

from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import unittest

from jieqi_rl.evaluation import (
    Competitor, EngineConfig, GameResult, PlayerFault, Settings, UCIEngine,
    evaluate, parse_bestmove, position_command, summarize,
)
from jieqi_rl.game import Game, action_code


DUMMY = """
import sys
import time

mode = sys.argv[1]
for raw in sys.stdin:
    line = raw.strip()
    if line == "uci":
        if mode == "bad-startup":
            sys.exit(2)
        print("id name test", flush=True)
        print("uciok", flush=True)
    elif line == "isready":
        print("readyok", flush=True)
    elif line.startswith("position") and mode == "bad-move":
        print("info string bad move b2b9", flush=True)
    elif line.startswith("go"):
        if mode == "timeout":
            time.sleep(10)
        elif mode == "exit":
            sys.exit(2)
        elif mode == "illegal":
            print("bestmove (none)", flush=True)
        else:
            print("bestmove b2b9", flush=True)
    elif line == "quit":
        sys.exit(0)
"""


class EvaluationTest(unittest.TestCase):
    def config(self, mode):
        return EngineConfig((sys.executable, "-u", "-c", DUMMY, mode), Path.cwd())

    def test_bestmove_with_optional_suffix(self):
        self.assertEqual(parse_bestmove("bestmove b2b9Rr ponder a0a1"), action_code("b2b9"))
        self.assertEqual(parse_bestmove("bestmove b2b9Rx"), action_code("b2b9"))
        with self.assertRaisesRegex(PlayerFault, "invalid bestmove"):
            parse_bestmove("bestmove b2b9garbage")

    def test_dark_capture_identity_only_available_to_capturer(self):
        with Game(516) as game:
            game.step(action_code("b2b9"))
            black = game.observe()
            command = position_command(black, False)
            reveal = black.history[-1].revealed_mover.value
            self.assertTrue(command.endswith(" moves b2b9" + reveal))
            self.assertTrue(position_command(black, True).endswith(" moves b2b9" + reveal + "x"))
            with self.assertRaisesRegex(ValueError, "side-to-move"):
                position_command(game.observe(0), False)
            game.step(black.legal_actions[0])
            red = game.observe()
            expected = reveal + red.history[0].captured_identity.value.lower()
            self.assertIn(" moves b2b9" + expected + " ", position_command(red, False))

    def test_same_opponent_view_serializes_identically_across_hidden_deals(self):
        with Game(0) as first, Game(516) as second:
            for game in (first, second):
                game.step(action_code("b2b9"))
            self.assertNotEqual(
                first.observe(0).history[0].captured_identity, second.observe(0).history[0].captured_identity,
            )
            for pad in (False, True):
                self.assertEqual(position_command(first.observe(), pad), position_command(second.observe(), pad))

    def test_uci_lifecycle_and_failure_types(self):
        with Game(8) as game:
            obs = game.observe()
            valid = UCIEngine(self.config("valid"), 300, 0, 2)
            try:
                self.assertEqual(valid.action(obs), action_code("b2b9"))
            finally:
                valid.close()
            self.assertEqual(valid.process.poll(), 0)
            self.assertFalse(valid.reader.is_alive())
            self.assertFalse(valid.writer.is_alive())
            for mode, fault in (("timeout", "timeout"), ("exit", "engine_exit"), ("illegal", "illegal_move"), ("bad-move", "protocol_error")):
                with self.subTest(mode=mode):
                    engine = UCIEngine(self.config(mode), 150, 0, 2)
                    try:
                        with self.assertRaises(PlayerFault) as error:
                            engine.action(obs)
                        self.assertEqual(error.exception.kind, fault)
                    finally:
                        engine.close()
                    self.assertIsNotNone(engine.process.poll())
            with self.assertRaises(PlayerFault) as error:
                UCIEngine(self.config("bad-startup"), 300, 0, 2)
            self.assertEqual(error.exception.kind, "startup_failure")

    def test_pairing_and_resource_caps(self):
        settings = Settings(pairs=2, seed=17, max_plies=2, movetime_ms=1000)
        a, b = (Competitor("random", settings) for _ in range(2))
        report = evaluate(a, b, settings)
        self.assertEqual(report["summary"]["ply_limits"], 4)
        self.assertEqual(report["summary"]["wdl_a"], {"wins": 0, "draws": 0, "losses": 0})
        pairs = list(zip(report["games"][::2], report["games"][1::2]))
        for first, second in pairs:
            self.assertEqual(first["deal"], second["deal"])
            self.assertEqual((first["a_color"], second["a_color"]), (0, 1))
            self.assertEqual((len(first["moves"]), len(second["moves"])), (2, 2))
        self.assertEqual(len({first["deal"] for first, _ in pairs}), 2)

    def test_model_players_stay_legal_and_sampling_follows_its_seed(self):
        import torch
        from jieqi_rl.model import ModelConfig, PolicyValueNet

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            net = PolicyValueNet(ModelConfig.small())
            legacy = {key: value for key, value in net.state_dict().items() if not key.startswith("outcome.")}
            torch.save(dict(model_config=asdict(net.config), model=legacy), path)
            settings = Settings(pairs=1, seed=5, max_plies=12, movetime_ms=5000)
            with self.assertRaisesRegex(ValueError, "search requires a rule-outcome value head"):
                Competitor(f"search:{path}", settings)
            sampled, direct = Competitor(f"sample:{path}", settings), Competitor(f"direct:{path}", settings)
            summary = evaluate(sampled, direct, settings)["summary"]
            self.assertEqual(summary["technical_by_player"], {"a": {}, "b": {}})
            self.assertEqual(summary["ply_limits"], 2)
            with Game(3) as game, sampled.player(1) as first, sampled.player(1) as same, sampled.player(2) as other:
                obs = game.observe()
                moves = [first(obs) for _ in range(16)]
                self.assertEqual(moves, [same(obs) for _ in range(16)])
                self.assertNotEqual(moves, [other(obs) for _ in range(16)])
                self.assertTrue(set(moves) <= set(obs.legal_actions))

    def test_search_uses_rule_outcomes_instead_of_shaped_values(self):
        import torch
        from jieqi_rl.model import ModelConfig, PolicyValueNet

        with tempfile.TemporaryDirectory() as folder, Game(3) as game:
            path = Path(folder) / "model.pt"
            net = PolicyValueNet(ModelConfig.small())
            with torch.no_grad():
                net.value[-1].weight.zero_()
                net.value[-1].bias.copy_(torch.tensor([2.0, 0.0, -2.0]))
                net.outcome[-1].weight.zero_()
                net.outcome[-1].bias.copy_(torch.tensor([-2.0, 0.0, 2.0]))
            torch.save(dict(model_config=asdict(net.config), model=net.state_dict()), path)
            settings = Settings(candidates=2, worlds=1, depth=0)
            searched = Competitor(f"search:{path}", settings)
            direct = Competitor(f"direct:{path}", settings)
            obs = game.observe()
            self.assertLess(float(searched.predict([obs])[1][0]), -0.8)
            self.assertGreater(float(direct.predict([obs])[1][0]), 0.8)
            with searched.player(0) as player:
                self.assertIn(player(obs), obs.legal_actions)

    def test_summary_excludes_unpaired_faults(self):
        pairs = [
            (GameResult(1, 0, 1), GameResult(1, 1, 0.5)),
            (GameResult(2, 0, 1), GameResult(2, 1, 0)),
            (GameResult(3, 0, None, "timeout", "b"), GameResult(3, 1, 0)),
        ]
        result = summarize(pairs)
        self.assertEqual(result["score_a_complete_pairs"], 0.625)
        self.assertEqual(result["completed_games"], 5)
        self.assertEqual(result["completed_pairs"], 2)
        self.assertEqual(result["wdl_a"], {"wins": 2, "draws": 1, "losses": 2})
        self.assertEqual(result["technical_by_player"]["b"], {"timeout": 1})
        self.assertEqual(result["score_a_paired_bootstrap_95"], [0.5, 0.75])


if __name__ == "__main__":
    unittest.main()
