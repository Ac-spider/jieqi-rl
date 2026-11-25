"""Observation-only policy and WDL value network for Jieqi."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .game import EVENT_BYTES, KIND_CODES as PIECE_IDS, Observation, dark_role, pack_event

SQUARES = 90
ACTIONS = SQUARES * SQUARES
HISTORY_LENGTH = 64
GLOBAL_FEATURES = 20
# Change the ranks only, keeping the file naming consistent in both colors.
FLIPPED_SQUARES = tuple((9 - square // 9) * 9 + square % 9 for square in range(SQUARES))


def _board_codes() -> np.ndarray:
    """Embedding IDs indexed by side to move, then by mover-relative square and ASCII piece code."""
    table = np.zeros((2, SQUARES, 128), dtype=np.uint8)
    for turn, order in enumerate((range(SQUARES), FLIPPED_SQUARES)):
        for position, square in enumerate(order):
            for piece in "RNBACPKrnbacpk":
                opposing = piece.islower() != bool(turn)
                table[turn, position, ord(piece)] = 7 * opposing + PIECE_IDS[piece.upper()]
            try:
                role = PIECE_IDS[dark_role(square)]
            except ValueError:
                continue  # Dark pieces only ever stand on their own starting squares.
            for piece in "Xx":
                opposing = piece.islower() != bool(turn)
                table[turn, position, ord(piece)] = 15 + 6 * opposing + role - 1
    return table.reshape(2, -1)


_BOARD_CODES = _board_codes()
_BOARD_OFFSETS = np.arange(SQUARES) * 128
_ORDERS = (np.arange(SQUARES), np.array(FLIPPED_SQUARES))
_FLIP = np.array(FLIPPED_SQUARES, dtype=np.uint8)


@dataclass(frozen=True, slots=True)
class ModelConfig:
    width: int = 768
    layers: int = 14
    heads: int = 12
    ffn_width: int = 3072
    history_width: int = 256
    history_layers: int = 2
    history_heads: int = 4
    history_tokens: int = 8
    action_width: int = 128

    @classmethod
    def small(cls) -> ModelConfig:
        """Same architecture at a scale suitable for CPU integration tests."""
        return cls(
            width=32, layers=2, heads=4, ffn_width=64, history_width=16,
            history_layers=2, history_heads=2, history_tokens=8, action_width=16,
        )

    @classmethod
    def reference(cls) -> ModelConfig:
        """A smaller policy with the same observation, action and WDL contracts."""
        return cls(width=512, layers=8, heads=8, ffn_width=2048, history_width=128)

    def __post_init__(self) -> None:
        if any(getattr(self, field.name) <= 0 for field in fields(self)):
            raise ValueError("Model dimensions and layer counts must be positive")
        if self.width % self.heads or self.history_width % self.history_heads:
            raise ValueError("Model widths must be divisible by their attention head counts")


@dataclass(frozen=True, slots=True)
class ModelInput:
    board: Tensor
    global_features: Tensor
    history: Tensor
    history_valid: Tensor
    black_to_move: Tensor
    legal_actions: Tensor

    def to(self, device: torch.device | str, non_blocking: bool = False) -> ModelInput:
        return ModelInput(*(getattr(self, field.name).to(device, non_blocking=non_blocking) for field in fields(self)))

    def index_select(self, indices: Tensor) -> ModelInput:
        return ModelInput(*(getattr(self, field.name).index_select(0, indices) for field in fields(self)))


@dataclass(frozen=True, slots=True)
class EncodedObservation:
    """One position in compact mover-relative arrays, encoded once and reused by every PPO epoch."""

    board: np.ndarray  # (90,) uint8 embedding IDs
    global_features: np.ndarray  # (GLOBAL_FEATURES,) float32
    history: np.ndarray  # (events <= HISTORY_LENGTH, EVENT_BYTES) uint8, oldest first
    black_to_move: bool
    legal_actions: np.ndarray  # (moves,) int16 absolute action IDs


def _encode_board(observation: Observation) -> np.ndarray:
    turn = observation.turn
    pieces = np.frombuffer(observation.board.encode("ascii"), dtype=np.uint8)
    return _BOARD_CODES[turn].take(_BOARD_OFFSETS + pieces.take(_ORDERS[turn]))


def _global_features(observation: Observation) -> list[float]:
    features = []
    for side in (observation.turn, 1 - observation.turn):
        pool = observation.pools[side]
        features.extend(count / maximum for count, maximum in zip(pool.candidates, (2, 2, 2, 2, 2, 5), strict=True))
        features.extend((pool.live_hidden_count / 15, pool.unknown_captured_count / 15))
    features.extend((
        observation.no_capture_plies / 80,
        observation.position_occurrences / 3,
        float(observation.in_check),
        len(observation.history) / 128,
    ))
    return features


def _encode_history(observation: Observation) -> np.ndarray:
    packed = getattr(observation, "packed_history", None)
    if packed is None:  # An observation built by hand rather than by Game.
        packed = b"".join(map(pack_event, observation.history[-HISTORY_LENGTH:]))
    recent = packed[-HISTORY_LENGTH * EVENT_BYTES:]
    events = np.frombuffer(recent, dtype=np.uint8).reshape(-1, EVENT_BYTES)
    if observation.turn:
        events = events.copy()
        events[:, 0] = _FLIP[events[:, 0]]
        events[:, 1] = _FLIP[events[:, 1]]
        events[:, 2] ^= 1  # The actor flag becomes "opponent of the side to move".
    return events


def encode_observation(observation: Observation) -> EncodedObservation:
    """Encode only the player-facing observation; retain absolute action IDs."""
    if observation.viewer is not None and observation.viewer != observation.turn:
        raise ValueError("The model requires the side-to-move observation")
    if not observation.legal_actions:
        raise ValueError("Model evaluation requires a nonterminal position with legal moves")
    return EncodedObservation(
        _encode_board(observation),
        np.array(_global_features(observation), dtype=np.float32),
        _encode_history(observation),
        bool(observation.turn),
        np.array(observation.legal_actions, dtype=np.int16),
    )


def collate(rows: Sequence[EncodedObservation], device: torch.device | str = "cpu") -> ModelInput:
    """Pad encoded positions into one batch. History is right-aligned; legal moves pad with ACTIONS."""
    if not rows:
        raise ValueError("At least one observation is required")
    history = np.zeros((len(rows), HISTORY_LENGTH, EVENT_BYTES), dtype=np.int64)
    valid = np.zeros((len(rows), HISTORY_LENGTH), dtype=np.bool_)
    legal = np.full((len(rows), max(len(row.legal_actions) for row in rows)), ACTIONS, dtype=np.int64)
    for index, row in enumerate(rows):
        events = len(row.history)
        if events:
            history[index, -events:] = row.history
            valid[index, -events:] = True
        legal[index, :len(row.legal_actions)] = row.legal_actions
    return ModelInput(
        torch.from_numpy(np.stack([row.board for row in rows]).astype(np.int64)),
        torch.from_numpy(np.stack([row.global_features for row in rows])),
        torch.from_numpy(history),
        torch.from_numpy(valid),
        torch.tensor([row.black_to_move for row in rows], dtype=torch.bool),
        torch.from_numpy(legal),
    ).to(device)


def encode_batch(observations: Sequence[Observation], device: torch.device | str = "cpu") -> ModelInput:
    return collate([encode_observation(observation) for observation in observations], device)


class EncoderBlock(nn.Module):
    def __init__(self, width: int, heads: int, ffn_width: int) -> None:
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.attention_out = nn.Linear(width, width)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, ffn_width), nn.GELU(), nn.Linear(ffn_width, width))

    def forward(self, tokens: Tensor, key_mask: Tensor | None = None) -> Tensor:
        batch, length, width = tokens.shape
        qkv = self.qkv(self.attention_norm(tokens)).reshape(batch, length, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=key_mask)
        tokens = tokens + self.attention_out(attended.transpose(1, 2).reshape(batch, length, width))
        return tokens + self.ffn(self.ffn_norm(tokens))


class HistoryEncoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.history_width
        self.origin = nn.Embedding(SQUARES, width)
        self.destination = nn.Embedding(SQUARES, width)
        self.actor = nn.Embedding(2, width)
        self.revealed = nn.Embedding(8, width)
        self.captured = nn.Embedding(9, width)
        self.captured_dark = nn.Embedding(2, width)
        self.age = nn.Embedding(HISTORY_LENGTH, width)
        self.summary = nn.Parameter(torch.empty(config.history_tokens, width))
        nn.init.normal_(self.summary, std=0.02)
        self.blocks = nn.ModuleList(
            EncoderBlock(width, config.history_heads, width * 4) for _ in range(config.history_layers)
        )
        self.projection = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, config.width))
        self.register_buffer("ages", torch.arange(HISTORY_LENGTH - 1, -1, -1), persistent=False)

    def forward(self, history: Tensor, valid: Tensor) -> Tensor:
        origin, destination, actor, revealed, captured, captured_dark = history.unbind(dim=-1)
        events = (
            self.origin(origin) + self.destination(destination) + self.actor(actor) +
            self.revealed(revealed) + self.captured(captured) + self.captured_dark(captured_dark) +
            self.age(self.ages)
        )
        summary = self.summary.unsqueeze(0).expand(history.shape[0], -1, -1)
        tokens = torch.cat((summary, events), dim=1)
        # The summary tokens remain visible when there are no history events yet.
        summary_valid = torch.ones_like(summary[..., 0], dtype=torch.bool)
        keep = torch.cat((summary_valid, valid), dim=1)[:, None, None, :]
        key_mask = torch.zeros_like(keep, dtype=torch.float32).masked_fill(~keep, -torch.inf)
        for block in self.blocks:
            tokens = block(tokens, key_mask)
        return self.projection(tokens[:, :summary.shape[1]])


class PolicyValueNet(nn.Module):
    """Shared board/history encoder with policy, training WDL and rules WDL heads."""

    def __init__(self, config: ModelConfig = ModelConfig()) -> None:
        super().__init__()
        self.config = config
        self.piece_embedding = nn.Embedding(27, config.width)
        self.rank_embedding = nn.Embedding(10, config.width)
        self.file_embedding = nn.Embedding(9, config.width)
        self.global_embedding = nn.Linear(GLOBAL_FEATURES, config.width)
        self.history_encoder = HistoryEncoder(config)
        self.blocks = nn.ModuleList(
            EncoderBlock(config.width, config.heads, config.ffn_width) for _ in range(config.layers)
        )
        self.output_norm = nn.LayerNorm(config.width)
        self.origins = nn.Linear(config.width, config.action_width)
        self.destinations = nn.Linear(config.width, config.action_width)
        self.value = nn.Sequential(nn.Linear(config.width, 256), nn.GELU(), nn.Linear(256, 3))
        self.outcome = nn.Sequential(nn.Linear(config.width, 256), nn.GELU(), nn.Linear(256, 3))
        self._reset_outcome()
        squares = torch.arange(SQUARES)
        self.register_buffer("squares", squares, persistent=False)
        self.register_buffer("ranks", squares // 9, persistent=False)
        self.register_buffer("files", squares % 9, persistent=False)
        self.register_buffer("flipped_squares", torch.tensor(FLIPPED_SQUARES), persistent=False)

    def _reset_outcome(self) -> None:
        """Start the rules head at uniform WDL without inheriting shaped predictions."""
        self.outcome[0].reset_parameters()
        nn.init.zeros_(self.outcome[-1].weight)
        nn.init.zeros_(self.outcome[-1].bias)

    def _policy(self, board: Tensor, black_to_move: Tensor, legal_actions: Tensor) -> Tensor:
        order = torch.where(black_to_move[:, None], self.flipped_squares, self.squares)
        indexes = order[:, :, None].expand(-1, -1, board.shape[-1])
        absolute_board = board.gather(1, indexes)
        origins, destinations = self.origins(absolute_board), self.destinations(absolute_board)
        # Keep the policy score and subsequent probability arithmetic in FP32 under AMP.
        with torch.autocast(device_type=board.device.type, enabled=False):
            scores = torch.bmm(origins.float(), destinations.float().transpose(1, 2))
            scores = scores.flatten(1) * self.config.action_width ** -0.5
        illegal = torch.ones((board.shape[0], ACTIONS + 1), dtype=torch.bool, device=board.device)
        illegal.scatter_(1, legal_actions, False)
        return scores.masked_fill(illegal[:, :-1], -torch.inf)

    def _packed_policy(self, board: Tensor, black_to_move: Tensor, legal_actions: Tensor) -> Tensor:
        padding = legal_actions == ACTIONS
        actions = legal_actions.masked_fill(padding, 0)
        # Project the canonical board once and score only the requested pairs.
        origins = self.origins(board).float()
        destinations = self.destinations(board).float()
        order = torch.where(black_to_move[:, None], self.flipped_squares, self.squares)
        origin_indexes = order.gather(1, actions // SQUARES)
        destination_indexes = order.gather(1, actions % SQUARES)
        width = self.config.action_width
        origins = origins.gather(1, origin_indexes.unsqueeze(-1).expand(-1, -1, width))
        destinations = destinations.gather(1, destination_indexes.unsqueeze(-1).expand(-1, -1, width))
        with torch.autocast(device_type=board.device.type, enabled=False):
            scores = (origins * destinations).sum(dim=-1) * width ** -0.5
        return scores.masked_fill(padding, -torch.inf)

    def forward(
        self, batch: ModelInput, *, include_outcome: bool = False, packed_policy: bool = False,
        value_only: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
        """Score absolute or packed actions, or return just the selected WDL logits."""
        board = self.piece_embedding(batch.board)
        board = board + self.rank_embedding(self.ranks) + self.file_embedding(self.files)
        history = self.history_encoder(batch.history, batch.history_valid)
        global_token = self.global_embedding(batch.global_features).unsqueeze(1)
        tokens = torch.cat((board, global_token, history), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.output_norm(tokens)
        summary = tokens[:, SQUARES]
        if value_only:
            value_head = self.outcome if include_outcome else self.value
            return value_head(summary).float()
        policy_head = self._packed_policy if packed_policy else self._policy
        logits = policy_head(tokens[:, :SQUARES], batch.black_to_move, batch.legal_actions)
        shaped = self.value(summary).float()
        if include_outcome:
            return logits, shaped, self.outcome(summary).float()
        return logits, shaped


def load_policy_state(model: PolicyValueNet, state: Mapping[str, Tensor]) -> bool:
    """Load a checkpoint strictly, allowing only a wholly absent legacy rules head."""
    expected = set(model.state_dict())
    supplied = set(state)
    outcome_keys = {f"outcome.{key}" for key in model.outcome.state_dict()}
    if expected - supplied == outcome_keys and supplied <= expected:
        model.load_state_dict(state, strict=False)
        model._reset_outcome()
        return False
    model.load_state_dict(state)
    return True


def expected_outcome(wdl_logits: Tensor, draw: float = 0.0) -> Tensor:
    """Expected result for the acting player: +1 for a win, ``draw`` for a draw, -1 for a loss."""
    probabilities = wdl_logits.float().softmax(dim=-1)
    value = probabilities[..., 0] - probabilities[..., 2]
    return value + draw * probabilities[..., 1] if draw else value


@torch.inference_mode()
def evaluate_model(
    model: PolicyValueNet,
    observations: Sequence[Observation],
    device: torch.device | str,
    *,
    true_outcome: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched inference adapter for agents and rollout search."""
    if model.training:
        raise ValueError("Set the model to eval mode before inference")
    device = torch.device(device)
    batch = encode_batch(observations, device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type in {"cuda", "npu"}):
        heads = model(batch, include_outcome=true_outcome)
        policy, wdl = heads[0], heads[-1]
    return policy.cpu().numpy(), expected_outcome(wdl).cpu().numpy()
