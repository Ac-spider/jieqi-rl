"""Observation-only policy and WDL value network for Jieqi."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .encoded_observation import ACTIONS, GLOBAL_FEATURES, HISTORY_LENGTH, SQUARES, EncodedObservation
from .game import EVENT_BYTES, KIND_CODES as PIECE_IDS, Observation, dark_role, pack_event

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
    action_q_width: int = 0
    critic_aux: bool = False
    # Hidden width of the geometric attention bias (Lc0 smolgen style) on board-to-board attention; 0 disables it.
    attention_bias: int = 0
    # Auxiliary training heads (opponent's reply, plies left); they do not change the policy or value outputs.
    auxiliary: bool = False
    # Training-only tactical head: for every occupied square, will that piece be captured within the next few
    # plies (a per-square target, as KataGo's ownership). It does not change the policy or value outputs.
    threat: bool = False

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
        if any(getattr(self, field.name) <= 0 for field in fields(self)
               if field.name not in {"action_q_width", "critic_aux", "attention_bias", "auxiliary", "threat"}):
            raise ValueError("Model dimensions and layer counts must be positive")
        if type(self.action_q_width) is not int or self.action_q_width < 0:
            raise ValueError("Action Q width must be a nonnegative integer")
        if type(self.attention_bias) is not int or self.attention_bias < 0:
            raise ValueError("Attention bias width must be a nonnegative integer")
        if type(self.auxiliary) is not bool or type(self.threat) is not bool:
            raise ValueError("Auxiliary and threat heads must be enabled with a boolean")
        if type(self.critic_aux) is not bool:
            raise ValueError("Critic auxiliaries must be enabled with a boolean")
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
        if key_mask is not None and key_mask.is_floating_point():
            key_mask = key_mask.to(query.dtype)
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


class ActionValueHead(nn.Module):
    """Rules-outcome expectation for a legal move from its mover's view."""

    def __init__(self, board_width: int, width: int) -> None:
        super().__init__()
        self.origin = nn.Linear(board_width, width)
        self.destination = nn.Linear(board_width, width)
        self.readout = nn.Linear(width, 1)
        self.reset_readout()

    def reset_readout(self) -> None:
        # Uniform initial action values preserve the base policy during migration.
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, board: Tensor, origins: Tensor, destinations: Tensor) -> Tensor:
        width = self.readout.in_features
        source = self.origin(board).gather(1, origins.unsqueeze(-1).expand(-1, -1, width))
        target = self.destination(board).gather(1, destinations.unsqueeze(-1).expand(-1, -1, width))
        return self.readout(source * target).squeeze(-1).float().tanh()


class CriticAuxHead(nn.Module):
    """Short-horizon tactical and visible-material predictions from the root mover's view."""

    def __init__(self, model_width: int) -> None:
        super().__init__()
        width = min(model_width, 128)
        self.input = nn.Linear(model_width, width)
        self.tactical = nn.Linear(width, 3)
        self.material = nn.Linear(width, 2)
        self.reset_readouts()

    def reset_readouts(self) -> None:
        for head in (self.tactical, self.material):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, summary: Tensor) -> tuple[Tensor, Tensor]:
        features = F.gelu(self.input(summary))
        # The material targets are signed horizon-5/10 changes divided by ten
        # soldier equivalents and clipped to [-1, 1].
        return self.tactical(features).float(), self.material(features).float().tanh()


class GeometricAttentionBias(nn.Module):
    """Per-layer, per-head additive biases for board-to-board attention logits.

    Two parts, both zero at initialisation so a grafted model computes exactly what its checkpoint did:
    a static table indexed by the rank and file offset between two squares (mover-relative board order), and a
    dynamic bias generated from the current board tokens through a small bottleneck, as Lc0's smolgen does. The
    final generator is shared by all layers.
    """

    COMPRESSED = 8

    def __init__(self, width: int, heads: int, layers: int, hidden: int) -> None:
        super().__init__()
        self.heads, self.hidden = heads, hidden
        ranks, files = torch.arange(SQUARES) // 9, torch.arange(SQUARES) % 9
        offsets = (ranks[:, None] - ranks[None, :] + 9) * 17 + (files[:, None] - files[None, :] + 8)
        self.register_buffer("offsets", offsets, persistent=False)
        self.static = nn.Parameter(torch.zeros(layers, heads, 19 * 17))
        self.compress = nn.ModuleList(nn.Linear(width, self.COMPRESSED) for _ in range(layers))
        self.summarise = nn.ModuleList(nn.Sequential(
            nn.Linear(SQUARES * self.COMPRESSED, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, heads * hidden), nn.GELU(),
        ) for _ in range(layers))
        self.head_norm = nn.LayerNorm(hidden)
        self.generator = nn.Linear(hidden, SQUARES * SQUARES, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.static)
        for module in self.modules():
            if module is not self and module is not self.generator and hasattr(module, "reset_parameters"):
                module.reset_parameters()
        nn.init.zeros_(self.generator.weight)

    def forward(self, tokens: Tensor, layer: int) -> Tensor:
        """Return a (batch, heads, tokens, tokens) bias; only the leading board-by-board block is nonzero."""
        batch, length, _ = tokens.shape
        board = tokens[:, :SQUARES]
        compressed = self.compress[layer](board).reshape(batch, SQUARES * self.COMPRESSED)
        summary = self.head_norm(self.summarise[layer](compressed).reshape(batch, self.heads, self.hidden))
        dynamic = self.generator(summary).reshape(batch, self.heads, SQUARES, SQUARES)
        bias = dynamic + self.static[layer][:, self.offsets]
        return F.pad(bias, (0, length - SQUARES, 0, length - SQUARES))


class AuxiliaryHeads(nn.Module):
    """Training-only targets: the opponent's next move over every absolute origin-destination pair (KataGo's
    opponent policy) and the plies left in the game, in hundreds (Lc0's moves-left head)."""

    def __init__(self, width: int, action_width: int) -> None:
        super().__init__()
        self.origins = nn.Linear(width, action_width)
        self.destinations = nn.Linear(width, action_width)
        self.moves_left = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 1))

    def reset_parameters(self) -> None:
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()

    def forward(self, absolute_board: Tensor, summary: Tensor) -> tuple[Tensor, Tensor]:
        width = self.origins.out_features
        with torch.autocast(device_type=absolute_board.device.type, enabled=False):
            scores = torch.bmm(self.origins(absolute_board.float()), self.destinations(absolute_board.float())
                               .transpose(1, 2)).flatten(1) * width ** -0.5
        return scores, F.softplus(self.moves_left(summary).float()).squeeze(-1)


class PolicyValueNet(nn.Module):
    """Shared board/history encoder with policy, WDL and optional move-value heads."""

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
        self.action_q = ActionValueHead(config.width, config.action_q_width) if config.action_q_width else None
        self.critic_aux = CriticAuxHead(config.width) if config.critic_aux else None
        self.attention_bias = (GeometricAttentionBias(config.width, config.heads, config.layers, config.attention_bias)
                               if config.attention_bias else None)
        self.auxiliary = AuxiliaryHeads(config.width, config.action_width) if config.auxiliary else None
        self.threat = (nn.Sequential(nn.Linear(config.width, 128), nn.GELU(), nn.Linear(128, 1))
                       if config.threat else None)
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

    def prepare_bf16_search(self) -> None:
        """Precast the linear layers of an eval-only replica served under CUDA BF16 autocast."""
        if self.training:
            raise ValueError("BF16 search requires an evaluation replica")
        device = self.piece_embedding.weight.device
        # Older PyTorch reports BF16 storage support even on GPUs that emulate arithmetic.
        cuda_version = torch.version.cuda
        if (device.type != "cuda" or cuda_version is None or int(cuda_version.split(".")[0]) < 11
                or torch.cuda.get_device_capability(device)[0] < 8):
            return
        # Autocast would round these same weights again on every search wave.
        # Embeddings, normalization and residual additions keep their original precision.
        self.requires_grad_(False)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                module.to(dtype=torch.bfloat16)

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

    def _legal_pair_indexes(
        self, black_to_move: Tensor, legal_actions: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        padding = legal_actions == ACTIONS
        actions = legal_actions.masked_fill(padding, 0)
        order = torch.where(black_to_move[:, None], self.flipped_squares, self.squares)
        return order.gather(1, actions // SQUARES), order.gather(1, actions % SQUARES), padding

    def _packed_policy(self, board: Tensor, origin_indexes: Tensor, destination_indexes: Tensor, padding: Tensor) -> Tensor:
        # Project the canonical board once and score only the requested pairs.
        origins = self.origins(board).float()
        destinations = self.destinations(board).float()
        width = self.config.action_width
        origins = origins.gather(1, origin_indexes.unsqueeze(-1).expand(-1, -1, width))
        destinations = destinations.gather(1, destination_indexes.unsqueeze(-1).expand(-1, -1, width))
        with torch.autocast(device_type=board.device.type, enabled=False):
            scores = (origins * destinations).sum(dim=-1) * width ** -0.5
        return scores.masked_fill(padding, -torch.inf)

    def forward(
        self, batch: ModelInput, *, include_outcome: bool = False, packed_policy: bool = False,
        value_only: bool = False, include_action_q: bool = False, include_critic_aux: bool = False,
        include_auxiliary: bool = False, include_threat: bool = False,
    ) -> Tensor | tuple[Tensor, ...]:
        """Score moves and values, appending elected auxiliary heads after core outputs."""
        if include_action_q and (self.action_q is None or value_only):
            raise ValueError("Action Q requires an enabled head and a policy forward")
        if include_critic_aux and self.critic_aux is None:
            raise ValueError("Critic auxiliary heads are disabled")
        if include_auxiliary and (self.auxiliary is None or value_only):
            raise ValueError("Auxiliary heads require an enabled head and a policy forward")
        if include_threat and (self.threat is None or value_only):
            raise ValueError("The threat head requires an enabled head and a policy forward")
        board = self.piece_embedding(batch.board)
        board = board + self.rank_embedding(self.ranks) + self.file_embedding(self.files)
        history = self.history_encoder(batch.history, batch.history_valid)
        global_token = self.global_embedding(batch.global_features).unsqueeze(1)
        tokens = torch.cat((board, global_token, history), dim=1)
        for layer, block in enumerate(self.blocks):
            bias = self.attention_bias(tokens, layer) if self.attention_bias is not None else None
            tokens = block(tokens, bias)
        tokens = self.output_norm(tokens)
        summary = tokens[:, SQUARES]
        if value_only:
            value_head = self.outcome if include_outcome else self.value
            value = value_head(summary).float()
            return (value, *self.critic_aux(summary)) if include_critic_aux else value
        board = tokens[:, :SQUARES]
        if packed_policy or include_action_q:
            origins, destinations, padding = self._legal_pair_indexes(batch.black_to_move, batch.legal_actions)
        if packed_policy:
            logits = self._packed_policy(board, origins, destinations, padding)
        else:
            logits = self._policy(board, batch.black_to_move, batch.legal_actions)
        shaped = self.value(summary).float()
        outputs = (logits, shaped)
        if include_outcome:
            outputs += (self.outcome(summary).float(),)
        if include_action_q:
            action_values = self.action_q(board, origins, destinations).masked_fill(padding, 0.0)
            if not packed_policy:
                absolute = action_values.new_zeros((board.shape[0], ACTIONS + 1))
                action_values = absolute.scatter(1, batch.legal_actions, action_values)[:, :ACTIONS]
            outputs += (action_values,)
        if include_critic_aux:
            outputs += self.critic_aux(summary)
        if include_auxiliary or include_threat:
            order = torch.where(batch.black_to_move[:, None], self.flipped_squares, self.squares)
            absolute_board = board.gather(1, order[:, :, None].expand(-1, -1, board.shape[-1]))
        if include_auxiliary:
            outputs += self.auxiliary(absolute_board, summary)
        if include_threat:
            # One logit per absolute square: the piece standing there now is captured within the horizon.
            outputs += (self.threat(absolute_board).float().squeeze(-1),)
        return outputs


def load_policy_state(model: PolicyValueNet, state: Mapping[str, Tensor]) -> bool:
    """Load a checkpoint strictly except for wholly absent optional value heads."""
    expected = set(model.state_dict())
    supplied = set(state)
    missing = expected - supplied
    heads = {"outcome": model.outcome, "action_q": model.action_q, "critic_aux": model.critic_aux,
             "attention_bias": model.attention_bias, "auxiliary": model.auxiliary, "threat": model.threat}
    missing_heads = set()
    optional = set()
    for name, head in heads.items():
        if head is not None:
            keys = {f"{name}.{key}" for key in head.state_dict()}
            if keys <= missing:
                optional.update(keys)
                missing_heads.add(name)
    model.load_state_dict(state, strict=not (optional and missing == optional and supplied <= expected))
    if "outcome" in missing_heads:
        model._reset_outcome()
    if "action_q" in missing_heads:
        model.action_q.origin.reset_parameters()
        model.action_q.destination.reset_parameters()
        model.action_q.reset_readout()
    if "critic_aux" in missing_heads:
        model.critic_aux.input.reset_parameters()
        model.critic_aux.reset_readouts()
    if "attention_bias" in missing_heads:
        model.attention_bias.reset_parameters()  # zero bias: the grafted model matches its checkpoint
    if "auxiliary" in missing_heads:
        model.auxiliary.reset_parameters()
    if "threat" in missing_heads:
        for module in model.threat:
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
    return "outcome" not in missing_heads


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
