"""Observation-only policy and WDL value network for Jieqi."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from .game import Observation

SQUARES = 90
ACTIONS = SQUARES * SQUARES
HISTORY_LENGTH = 64
PIECE_IDS = {kind: index for index, kind in enumerate("RNBACPK", start=1)}
GLOBAL_FEATURES = 20
# Change the ranks only, keeping the file naming consistent in both colors.
FLIPPED_SQUARES = tuple((9 - square // 9) * 9 + square % 9 for square in range(SQUARES))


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


def _encode_board(observation: Observation, order: tuple[int, ...]) -> list[int]:
    from .game import dark_role

    codes = []
    for square in order:
        piece = observation.board[square]
        if piece == ".":
            codes.append(0)
            continue
        opposing = piece.islower() != bool(observation.turn)
        if piece.upper() == "X":
            codes.append(15 + 6 * opposing + PIECE_IDS[dark_role(square)] - 1)
        else:
            codes.append(7 * opposing + PIECE_IDS[piece.upper()])
    return codes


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


def _encode_history(observation: Observation, order: tuple[int, ...]) -> tuple[list[list[int]], list[bool]]:
    events = []
    for move in observation.history[-HISTORY_LENGTH:]:
        identity = PIECE_IDS.get(move.captured_identity, 0)
        if move.captured and not identity:
            identity = 8  # Captured, identity unavailable to this viewer.
        events.append([
            order[move.origin], order[move.destination],
            int((move.actor == "black") != bool(observation.turn)),
            PIECE_IDS.get(move.revealed_mover, 0),
            identity, int(move.captured_was_hidden),
        ])
    padding = HISTORY_LENGTH - len(events)
    return [[0] * 6 for _ in range(padding)] + events, [False] * padding + [True] * len(events)


def encode_batch(observations: Sequence[Observation], device: torch.device | str = "cpu") -> ModelInput:
    """Encode only the player-facing observation; retain absolute action IDs."""
    if not observations:
        raise ValueError("At least one observation is required")
    if any(observation.viewer is not None and observation.viewer != observation.turn for observation in observations):
        raise ValueError("The model requires the side-to-move observation")
    if any(not observation.legal_actions for observation in observations):
        raise ValueError("Model evaluation requires a nonterminal position with legal moves")
    max_actions = max(len(observation.legal_actions) for observation in observations)
    boards, globals_, histories, valid, actions = [], [], [], [], []
    for observation in observations:
        order = FLIPPED_SQUARES if observation.turn else tuple(range(SQUARES))
        boards.append(_encode_board(observation, order))
        globals_.append(_global_features(observation))
        history, history_valid = _encode_history(observation, order)
        histories.append(history)
        valid.append(history_valid)
        legal = list(observation.legal_actions)
        actions.append(legal + [ACTIONS] * (max_actions - len(legal)))
    return ModelInput(
        torch.tensor(boards, dtype=torch.long),
        torch.tensor(globals_, dtype=torch.float32),
        torch.tensor(histories, dtype=torch.long),
        torch.tensor(valid, dtype=torch.bool),
        torch.tensor([bool(observation.turn) for observation in observations], dtype=torch.bool),
        torch.tensor(actions, dtype=torch.long),
    ).to(device)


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
    """Shared board/history encoder with masked origin-destination and WDL heads."""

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
        squares = torch.arange(SQUARES)
        self.register_buffer("squares", squares, persistent=False)
        self.register_buffer("ranks", squares // 9, persistent=False)
        self.register_buffer("files", squares % 9, persistent=False)
        self.register_buffer("flipped_squares", torch.tensor(FLIPPED_SQUARES), persistent=False)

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

    def forward(self, batch: ModelInput) -> tuple[Tensor, Tensor]:
        board = self.piece_embedding(batch.board)
        board = board + self.rank_embedding(self.ranks) + self.file_embedding(self.files)
        history = self.history_encoder(batch.history, batch.history_valid)
        global_token = self.global_embedding(batch.global_features).unsqueeze(1)
        tokens = torch.cat((board, global_token, history), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.output_norm(tokens)
        logits = self._policy(tokens[:, :SQUARES], batch.black_to_move, batch.legal_actions)
        return logits, self.value(tokens[:, SQUARES]).float()


def expected_outcome(wdl_logits: Tensor) -> Tensor:
    """Expected +1/0/-1 game result in the acting player's perspective."""
    probabilities = wdl_logits.float().softmax(dim=-1)
    return probabilities[..., 0] - probabilities[..., 2]


@torch.inference_mode()
def evaluate_model(
    model: PolicyValueNet,
    observations: Sequence[Observation],
    device: torch.device | str,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched inference adapter for agents and rollout search."""
    if model.training:
        raise ValueError("Set the model to eval mode before inference")
    device = torch.device(device)
    batch = encode_batch(observations, device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type in {"cuda", "npu"}):
        policy, wdl = model(batch)
    return policy.cpu().numpy(), expected_outcome(wdl).cpu().numpy()
