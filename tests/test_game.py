"""Native tournament rules and the boundary between truth and observations."""

from random import Random
import unittest

from jieqi_rl.game import Game, action_code, load_rules, pack_event
from jieqi.native import NativeRules
from jieqi.setup import Color


class GameTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_rules()

    def test_hidden_deals_have_one_initial_information_set(self):
        with Game(1) as first, Game(2) as second:
            observation = first.observe()
            self.assertEqual(observation, second.observe())
            self.assertEqual(len(observation.board), 90)
            self.assertEqual(observation.board.count("X"), 15)
            self.assertEqual(observation.board.count("x"), 15)
            self.assertEqual(len(observation.legal_actions), 44)
            self.assertIn(action_code("b2b9"), observation.legal_actions)
            self.assertEqual(observation.pikafish_fen(),
                             "xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX"
                             " w R2A2C2P5N2B2r2a2c2p5n2b2 0 1")

    def test_explicit_upstream_rules_match_the_default_game(self):
        rules = NativeRules(load_rules().library_path)
        with Game(127) as default, Game(127, rules=rules) as injected:
            self.assertEqual(injected.observe(), default.observe())
            move = action_code("b2b9")
            default.step(move)
            injected.step(move)
            self.assertEqual(injected.observe(), default.observe())
            with injected.fork() as fork, injected.redeal(Random(44)) as sampled:
                self.assertEqual(fork.observe(), default.observe())
                self.assertEqual(sampled.observe(), default.observe())

    def test_dark_on_dark_capture_has_one_public_reveal_and_one_private_identity(self):
        with Game(127) as game:
            game.step(action_code("b2b9"))
            red, black = game.observe(0), game.observe()
            self.assertEqual(red.history[-1].revealed_mover, black.history[-1].revealed_mover)
            self.assertIsNotNone(red.history[-1].captured_identity)
            self.assertIsNone(black.history[-1].captured_identity)
            self.assertTrue(black.history[-1].captured_was_hidden)
            self.assertEqual(black.pools[1].unknown_captured_count, 1)
            self.assertEqual(red.pools[1].unknown_captured_count, 0)
            self.assertEqual(black.pools[1].live_hidden_count, 14)
            self.assertEqual(len(red.protocol_moves()[0]), 6)
            self.assertEqual(len(black.protocol_moves()[0]), 5)
            self.assertEqual(black.protocol_moves(pad_reveals=True)[0][-1], "x")
            self.assertEqual(black.no_capture_plies, 0)

            rng = Random(109)
            private_identities = set()
            for _ in range(24):
                with Game.from_observation(black, rng) as sampled:
                    self.assertEqual(sampled.observe(), black)
                    private_identities.add(sampled.observe(0).history[-1].captured_identity)
            self.assertGreater(len(private_identities), 1)

            # Once red is active again, its observed capture constrains every sampled world.
            game.step(black.legal_actions[0])
            red = game.observe()
            with Game.from_observation(red, rng) as sampled:
                self.assertEqual(sampled.observe(), red)
                self.assertIsNone(sampled.observe(1).history[0].captured_identity)

    def test_illegal_move_leaves_game_unchanged_and_forks_are_independent(self):
        with Game(41) as original:
            initial = original.observe()
            self.assertNotIn(action_code("a0a5"), initial.legal_actions)
            with self.assertRaises(ValueError):
                original.step(action_code("a0a5"))
            self.assertEqual(original.observe(), initial)
            with original.fork() as first, original.fork() as second:
                action = initial.legal_actions[0]
                first.step(action)
                second.step(action)
                self.assertEqual(first.observe(), second.observe())
                self.assertEqual(original.observe(), initial)

    def test_native_fork_preserves_repetition_and_terminal_precedence(self):
        quiet_cycle = tuple(map(action_code, ("e0e1", "e9e8", "e1e0", "e8e9")))
        with Game(70) as game:
            for action in quiet_cycle:
                game.step(action)
            self.assertIsNone(game.outcome)
            self.assertEqual(game.observe().position_occurrences, 2)
            with game.fork() as branch:
                for action in quiet_cycle:
                    branch.step(action)
                self.assertEqual(branch.outcome, 0)
                self.assertEqual(branch.observe().position_occurrences, 3)
                self.assertEqual(branch.observe().legal_actions, ())
                with self.assertRaises(ValueError):
                    branch.step(quiet_cycle[0])
            self.assertIsNone(game.outcome)
            self.assertEqual(game.observe().position_occurrences, 2)

    def test_incremental_public_and_private_projection_match_upstream(self):
        rng = Random(402)
        with Game(714) as game:
            for _ in range(160):
                for viewer, color in enumerate((Color.RED, Color.BLACK)):
                    actual = game.observe(viewer)
                    reference = game._record.observe(color)
                    self.assertEqual(actual.board, reference.board)
                    self.assertEqual(actual.history, reference.history)
                    self.assertEqual(actual.pools, reference.pools)
                    self.assertEqual(actual.no_capture_plies, reference.no_capture_plies)
                    self.assertEqual(actual.packed_history, b"".join(map(pack_event, actual.history)))
                if game.outcome is not None:
                    self.assertFalse(game.observe().legal_actions)
                    break
                game.step(rng.choice(game.observe().legal_actions))

    def test_legal_actions_match_the_upstream_coordinate_interface(self):
        rng = Random(12)
        with Game(3) as game:
            for _ in range(60):
                if game.outcome is not None:
                    break
                snapshot = game._snapshot
                upstream = tuple(map(action_code, game._rules.legal_moves(snapshot.board, snapshot.turn)))
                self.assertEqual(game.observe().legal_actions, upstream)
                game.step(rng.choice(upstream))

    def test_redeal_equals_a_replayed_sample_of_the_same_observation(self):
        rng = Random(77)
        private_captures = 0
        with Game(2024) as game:
            for ply in range(400):
                if game.outcome is not None:
                    break
                observation = game.observe()
                if ply % 7 == 0:
                    private_captures += sum(
                        event.captured_was_hidden and event.captured_identity is None for event in observation.history
                    )
                    seed = rng.getrandbits(32)
                    with Game.from_observation(observation, Random(seed)) as replayed, \
                            game.redeal(Random(seed)) as redealt, replayed.redeal(Random(seed)) as chained:
                        for fast in (redealt, chained):
                            fast._record.assert_invariants()
                            self.assertEqual(fast._record, replayed._record)
                            self.assertEqual(fast._pools, replayed._pools)
                            for viewer in (0, 1):
                                self.assertEqual(fast.observe(viewer), replayed.observe(viewer))
                                self.assertEqual(
                                    fast.observe(viewer).packed_history, replayed.observe(viewer).packed_history,
                                )
                            action = rng.choice(observation.legal_actions)
                            with fast.fork() as moved, replayed.fork() as reference:
                                moved.step(action)
                                reference.step(action)
                                self.assertEqual(moved.outcome, reference.outcome)
                                for viewer in (0, 1):
                                    self.assertEqual(moved.observe(viewer), reference.observe(viewer))
                        self.assertEqual(game.observe(), observation)
                game.step(rng.choice(observation.legal_actions))
        # The interesting case is covered: the mover lost dark pieces it could not identify.
        self.assertGreater(private_captures, 0)


if __name__ == "__main__":
    unittest.main()
