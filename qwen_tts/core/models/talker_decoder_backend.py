# coding=utf-8
"""Pluggable decoder backends for Qwen3TTSTalker (torch fallback | megakernel)."""

from __future__ import annotations

import abc
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import torch
from transformers.cache_utils import Cache

if TYPE_CHECKING:
    from .configuration_qwen3_tts import Qwen3TTSTalkerConfig
    from .modeling_qwen3_tts import Qwen3TTSTalkerModel


@dataclass
class BackendOutput:
    """Result of one talker decoder forward (prefill or single-token decode)."""

    last_hidden: torch.Tensor  # (B, S, hidden_size); S==1 at decode time
    past_key_values: Optional[Cache] = None  # torch path only; megakernel owns its cache
    hidden_states: Optional[Any] = None  # passthrough of model all_hidden_states (when requested)
    attentions: Optional[Any] = None  # passthrough of model attentions (when requested)


class TalkerDecoderBackend(abc.ABC):
    """Abstract backend replacing Qwen3TTSTalkerModel.forward() in the hot path."""

    @abc.abstractmethod
    def prefill(
        self,
        *,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: Optional[Cache],
        cache_position: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        **kwargs: Any,
    ) -> BackendOutput:
        """Multi-token prompt pass. Always routed to torch today."""
        ...

    @abc.abstractmethod
    def decode_step(
        self,
        *,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
        past_key_values: Optional[Cache] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        **kwargs: Any,
    ) -> BackendOutput:
        """Single-token decode pass (inputs_embeds.shape[1] == 1)."""
        ...


class TorchTalkerDecoderBackend(TalkerDecoderBackend):
    """Thin wrapper around existing Qwen3TTSTalkerModel.forward().

    This is a transparent passthrough: prefill and decode are identical and both
    delegate to the stock torch layer loop. It is the local-dev / no-CUDA default,
    and the reference path the megakernel backend is validated against.
    """

    def __init__(self, talker_model: Qwen3TTSTalkerModel) -> None:
        self._model = talker_model

    def _forward(
        self,
        *,
        inputs_embeds: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        past_key_values: Optional[Cache],
        cache_position: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        **kwargs: Any,
    ) -> BackendOutput:
        outputs = self._model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            **kwargs,
        )
        return BackendOutput(
            last_hidden=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prefill(self, **kwargs: Any) -> BackendOutput:
        return self._forward(**kwargs)

    def decode_step(self, **kwargs: Any) -> BackendOutput:
        return self._forward(**kwargs)


def _megakernel_repo_root() -> Path:
    # .../experiments/Qwen3-TTS/qwen_tts/core/models/ -> experiments/qwen_megakernel
    return Path(__file__).resolve().parents[4] / "qwen_megakernel"


class MegakernelTalkerDecoderBackend(TalkerDecoderBackend):
    """CUDA megakernel decode; prefill still delegates to torch."""

    def __init__(self, talker_model: Qwen3TTSTalkerModel, config: Qwen3TTSTalkerConfig) -> None:
        self._talker_model = talker_model
        self._config = config
        self._torch = TorchTalkerDecoderBackend(talker_model)
        self._decoder = None
        self._synced = False

    @classmethod
    def from_talker(
        cls, talker_model: Qwen3TTSTalkerModel, config: Qwen3TTSTalkerConfig
    ) -> MegakernelTalkerDecoderBackend:
        return cls(talker_model, config)

    def _ensure_decoder(self) -> None:
        if self._decoder is not None:
            return
        mk_root = _megakernel_repo_root()
        if str(mk_root) not in sys.path:
            sys.path.insert(0, str(mk_root))
        from qwen_megakernel.build import get_extension
        from qwen_megakernel.model import Decoder, load_talker_weights

        get_extension()
        weights = load_talker_weights(
            self._talker_model.state_dict(),
            rope_theta=float(self._config.rope_theta),
        )
        self._decoder = Decoder(weights=weights)

    def _sync_kv_from_hf_cache(
        self,
        past_key_values: Optional[Cache],
        cache_position: torch.Tensor,
    ) -> None:
        """One-time copy of torch prefill KV into the megakernel cache (5090 validation pending)."""
        if self._synced or past_key_values is None:
            return
        self._ensure_decoder()
        seq_len = past_key_values.get_seq_length()
        if seq_len > 0:
            keys_per_layer = []
            values_per_layer = []
            for layer in past_key_values.layers:
                keys_per_layer.append(layer.keys[0])
                values_per_layer.append(layer.values[0])
            self._decoder.import_kv_cache(keys_per_layer, values_per_layer, seq_len)
        self._decoder._position = int(cache_position[0].item())
        self._synced = True

    def prefill(
        self,
        *,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: Optional[Cache],
        cache_position: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        **kwargs: Any,
    ) -> BackendOutput:
        self._synced = False
        if self._decoder is not None:
            self._decoder.reset()
        return self._torch.prefill(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
            attention_mask=attention_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            **kwargs,
        )

    def decode_step(
        self,
        *,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
        past_key_values: Optional[Cache] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        **kwargs: Any,
    ) -> BackendOutput:
        if inputs_embeds.shape[0] != 1 or inputs_embeds.shape[1] != 1:
            raise ValueError(
                f"megakernel decode expects inputs_embeds (1, 1, H), got {tuple(inputs_embeds.shape)}"
            )
        self._ensure_decoder()
        self._sync_kv_from_hf_cache(past_key_values, cache_position)
        position = int(cache_position[0].item())
        self._decoder.forward_embed(inputs_embeds[0, 0], position=position)
        last_hidden = self._decoder.last_hidden.to(dtype=inputs_embeds.dtype, device=inputs_embeds.device)
        return BackendOutput(
            last_hidden=last_hidden,
            past_key_values=past_key_values,
        )


def build_talker_decoder_backend(
    config: Qwen3TTSTalkerConfig,
    talker_model: Qwen3TTSTalkerModel,
) -> TalkerDecoderBackend:
    """Factory: config.decoder_backend selects implementation."""
    if config.decoder_backend == "megakernel":
        return MegakernelTalkerDecoderBackend.from_talker(talker_model, config)
    return TorchTalkerDecoderBackend(talker_model)
