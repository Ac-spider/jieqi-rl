"""Persistent CPU search lanes sharing one parent-owned model evaluator."""

from __future__ import annotations

import math
import multiprocessing as mp
import traceback
from collections.abc import Sequence
from contextlib import ExitStack
from multiprocessing.connection import Connection, wait
from random import Random
from time import monotonic
from typing import Protocol

import numpy as np

from .az_search import (
    GumbelQuality, PUCTSearch, RootBudget, SearchResult, TacticalFactory, WorldFactory, _matching_observations,
)
from .game import Game, Observation
from .model import EncodedObservation, encode_observation


class EncodedEvaluator(Protocol):
    def __call__(self, rows: list[EncodedObservation], *, policy: bool, record_root: bool): ...


_OPTIONS = (
    "simulations", "max_simulations", "adaptive_margin", "prediction_cache_size", "paired_diagnostics",
    "c_puct", "batch_size", "dirichlet_alpha", "dirichlet_fraction", "root_selection",
    "gumbel_candidates", "gumbel_scale", "gumbel_c_visit", "gumbel_c_scale",
)


def _pack_predictions(rows):
    """Pad compact rows to this request's own maximum legal width."""
    logits = np.full((len(rows), max(len(row[0]) for row in rows)), -np.inf, dtype=rows[0][0].dtype)
    values = np.empty(len(rows), dtype=rows[0][1].dtype)
    for index, (scores, value) in enumerate(rows):
        logits[index, :len(scores)] = scores
        values[index] = value
    return logits, values


def _lane(connection: Connection, settings: dict, seed: str) -> None:
    """Workers never receive a model, live referee, or the real deal."""
    try:
        replay_rng = Random(f"{seed}/replay")
        root_rows = None
        root_offset = 0

        def predict(observations, *, policy=True):
            connection.send(("predict", policy, [encode_observation(view) for view in observations]))
            tag, result = connection.recv()
            if tag != "predictions":
                raise RuntimeError(f"unexpected search driver response {tag!r}")
            return result

        def explicit_root_predictions(observations, *, policy=True):
            nonlocal root_offset
            start = root_offset
            root_offset += len(observations)
            return _pack_predictions(root_rows[start:root_offset])

        search = PUCTSearch(predict, **settings, rng=Random(seed))
        connection.send(("ready",))
        while True:
            tag, *payload = connection.recv()
            if tag == "close":
                return
            if tag == "clear":
                search.clear_prediction_cache()
                connection.send(("cleared",))
                continue
            if tag != "evaluate":
                raise RuntimeError(f"unexpected search driver request {tag!r}")
            views, root_rows, tactical, budgets = payload
            root_offset = 0
            search.root_evaluator = explicit_root_predictions if root_rows is not None else None
            with ExitStack() as stack:
                if tactical:
                    # Rebuild the full referee ledger once, then reuse the
                    # resampled public state for both tactics and leaf search.
                    games = [stack.enter_context(Game.from_observation(view, replay_rng)) for view in views]
                    results = search.evaluate(views, world_factories=[game.redeal for game in games],
                                              tactical_factories=[game.tactical_outcomes for game in games],
                                              budgets=budgets)
                else:
                    results = search.evaluate(views, budgets=budgets)
            connection.send(("result", results, search.last_cache_hits))
    except EOFError:
        return
    except Exception:
        try:
            connection.send(("error", traceback.format_exc()))
        except (OSError, EOFError):
            pass
    finally:
        connection.close()


class ParallelPUCTSearch:
    """Parallelize referee traversal and merge CPU-encoded requests on the parent.

    A single worker delegates to the supplied search exactly. Parallel workers
    use seeded private search streams and reconstruct from each player's view.
    Live world/tactical factories are never called or sent to workers. Supplying
    tactical factories enables the canonical public rule proof in each lane.
    """

    def __init__(
        self, search: PUCTSearch, encoded_evaluator: EncodedEvaluator, *, workers: int, seed: int,
        merge_wait: float = 0.002, worker_timeout: float = 300,
    ) -> None:
        if workers < 1:
            raise ValueError("search workers must be positive")
        if not (math.isfinite(merge_wait) and math.isfinite(worker_timeout) and 0 <= merge_wait < worker_timeout):
            raise ValueError("search merge wait must be nonnegative and less than the worker timeout")
        self.search = search
        self.evaluator = encoded_evaluator
        self.workers = workers
        self.seed = seed
        self.merge_wait = merge_wait
        self.worker_timeout = worker_timeout
        self._lanes: list[tuple[mp.Process, Connection]] = []
        self._closed = False
        self.last_network_batches = 0
        self.last_network_rows = 0
        self.last_cache_hits = 0
        self.last_quality: tuple[GumbelQuality, ...] = ()

    def _start(self, count: int) -> None:
        ctx = mp.get_context("spawn")
        settings = {name: getattr(self.search, name) for name in _OPTIONS}
        starting = set()
        for index in range(len(self._lanes), count):
            peer, child = ctx.Pipe()
            process = ctx.Process(target=_lane, args=(child, settings, f"search/{self.seed}/{index}"),
                                  name=f"jieqi-search-{index}", daemon=True)
            try:
                process.start()
            except BaseException:
                peer.close()
                raise
            finally:
                child.close()
            self._lanes.append((process, peer))
            starting.add(peer)
        while starting:
            for peer in self._wait(starting, self.worker_timeout, required=True):
                if self._receive(peer) != ("ready",):
                    raise RuntimeError("invalid CPU search lane startup acknowledgement")
                starting.remove(peer)

    def __enter__(self) -> ParallelPUCTSearch:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        self._close(abort=False)

    def _close(self, *, abort: bool) -> None:
        self._closed = True
        lanes, self._lanes = self._lanes, []
        for process, connection in lanes:
            try:
                if process.is_alive():
                    if abort:
                        process.terminate()
                    else:
                        connection.send(("close",))
            except (OSError, EOFError):
                pass
            finally:
                connection.close()
        for process, _ in lanes:
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()

    def clear_prediction_cache(self) -> None:
        """Clear parent and persistent lane caches after replacing the checkpoint."""
        if self._closed:
            raise RuntimeError("search worker pool is closed")
        self.search.clear_prediction_cache()
        pending = {connection for _, connection in self._lanes}
        try:
            for connection in pending:
                connection.send(("clear",))
            while pending:
                for connection in self._wait(pending, self.worker_timeout, required=True):
                    if self._receive(connection) != ("cleared",):
                        raise RuntimeError("invalid cache clear acknowledgement from search worker")
                    pending.remove(connection)
        except BaseException:
            self._close(abort=True)
            raise

    def _wait(self, peers, timeout: float, *, required: bool = False) -> list[Connection]:
        ready = wait(peers, timeout=timeout)
        if not ready and required:
            raise TimeoutError("timed out waiting for a CPU search lane")
        return ready

    @staticmethod
    def _receive(connection: Connection):
        try:
            message = connection.recv()
        except (OSError, EOFError) as error:
            raise RuntimeError("CPU search lane exited while processing a request") from error
        if message[0] == "error":
            raise RuntimeError(f"CPU search lane failed:\n{message[1]}")
        return message

    def _predict(self, rows: list[EncodedObservation], *, policy: bool, root: bool = False):
        self.last_network_batches += 1
        self.last_network_rows += len(rows)
        logits, values = self.evaluator(rows, policy=policy, record_root=root)
        if not isinstance(values, np.ndarray) or values.shape != (len(rows),):
            raise ValueError("encoded search evaluator must return one value per row")
        if policy and (
            not isinstance(logits, np.ndarray) or logits.ndim != 2 or len(logits) != len(rows)
            or logits.shape[1] < max(len(row.legal_actions) for row in rows)
        ):
            raise ValueError("encoded search evaluator must return logits in packed legal order")
        return logits, values

    def _root_predictions(self, views: Sequence[Observation]):
        """Record explicit root diagnostics once, in the caller's original order."""
        if self.search.root_evaluator is None:
            return None
        predictions = []
        size = self.search.batch_size
        for first in range(0, len(views), size):
            rows = [encode_observation(view) for view in views[first:first + size]]
            logits, values = self._predict(rows, policy=True, root=True)
            predictions.extend((policy[:len(row.legal_actions)].copy(), value)
                               for row, policy, value in zip(rows, logits, values, strict=True))
        return predictions

    def _merge_predictions(self, requests) -> None:
        size = self.search.batch_size
        for policy in (True, False):
            matching = [(peer, rows) for peer, wants_policy, rows in requests if wants_policy == policy]
            all_rows = [row for _, rows in matching for row in rows]
            predictions = []
            for first in range(0, len(all_rows), size):
                rows = all_rows[first:first + size]
                logits, values = self._predict(rows, policy=policy)
                predictions.extend((logits[index, :len(row.legal_actions)] if policy else None, values[index])
                                   for index, row in enumerate(rows))
            first = 0
            for peer, rows in matching:
                portion = predictions[first:first + len(rows)]
                first += len(rows)
                result = _pack_predictions(portion) if policy else (None, np.asarray([value for _, value in portion]))
                peer.send(("predictions", result))

    def evaluate(
        self, observations: Sequence[Observation], *, world_factories: Sequence[WorldFactory] | None = None,
        tactical_factories: Sequence[TacticalFactory] | None = None,
        budgets: Sequence[RootBudget | None] | None = None,
    ) -> list[SearchResult]:
        if self._closed:
            raise RuntimeError("search worker pool is closed")
        if self.workers == 1:
            result = self.search.evaluate(observations, world_factories=world_factories,
                                          tactical_factories=tactical_factories, budgets=budgets)
            self.last_network_batches = self.search.last_network_batches
            self.last_network_rows = self.search.last_network_rows
            self.last_cache_hits = self.search.last_cache_hits
            self.last_quality = self.search.last_quality
            return result

        self.last_network_batches = self.last_network_rows = self.last_cache_hits = 0
        self.last_quality = ()
        if any(view.viewer is not None and view.viewer != view.turn for view in observations):
            raise ValueError("search requires the side-to-move observation")
        if any(not view.legal_actions for view in observations):
            raise ValueError("search requires nonterminal root observations")
        for name, factories in (("world_factories", world_factories), ("tactical_factories", tactical_factories)):
            if factories is not None and (
                len(factories) != len(observations) or any(not callable(factory) for factory in factories)
            ):
                raise ValueError(f"{name} must supply one callable per root")
        if tactical_factories is not None:
            for view, factory in zip(observations, tactical_factories, strict=True):
                game = getattr(factory, "__self__", None)
                if (not isinstance(game, Game) or getattr(factory, "__func__", None) is not Game.tactical_outcomes
                        or not _matching_observations(view, game.observe())):
                    raise ValueError("parallel tactical search requires the matching bound Game.tactical_outcomes")
        if budgets is not None and len(budgets) != len(observations):
            raise ValueError("budgets must supply one entry per root")
        if not observations:
            return []

        chunks = min(self.workers, len(observations))
        active = {}
        output = [[] for _ in range(chunks)]
        try:
            self._start(chunks)
            root_predictions = self._root_predictions(observations)
            for index, (_, peer) in enumerate(self._lanes[:chunks]):
                start, end = index * len(observations) // chunks, (index + 1) * len(observations) // chunks
                roots = root_predictions[start:end] if root_predictions is not None else None
                peer.send(("evaluate", observations[start:end], roots, tactical_factories is not None,
                           None if budgets is None else list(budgets[start:end])))
                active[peer] = index
            while active:
                ready = self._wait(active, self.worker_timeout, required=True)
                gathered = []
                deadline = monotonic() + self.merge_wait
                while ready:
                    busy = set()
                    for peer in ready:
                        tag, *payload = self._receive(peer)
                        if tag == "predict":
                            gathered.append((peer, *payload))
                            busy.add(peer)
                        elif tag == "result":
                            rows, cache_hits = payload
                            output[active.pop(peer)] = rows
                            self.last_cache_hits += cache_hits
                        else:
                            raise RuntimeError(f"unexpected CPU search lane response {tag!r}")
                    waiting = set(active).difference(busy, (peer for peer, _, _ in gathered))
                    ready = self._wait(waiting, max(0.0, deadline - monotonic())) if waiting and gathered else []
                self._merge_predictions(gathered)
        except BaseException:
            self._close(abort=True)
            raise
        result = [row for chunk in output for row in chunk]
        self.last_quality = tuple(row.quality for row in result if row.quality is not None)
        return result
