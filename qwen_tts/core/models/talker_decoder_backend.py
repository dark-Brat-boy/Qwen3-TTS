# coding=utf-8
"""Pluggable decoder backends for Qwen3TTSTalker (torch fallback | megakernel)."""

from __future__ import annotations

import abc
from dataclasses import dataclass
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


class MegakernelTalkerDecoderBackend(TalkerDecoderBackend):
    """CUDA megakernel decode; prefill still delegates to torch."""

    def __init__(self, talker_model: Qwen3TTSTalkerModel, config: Qwen3TTSTalkerConfig) -> None:
        self._talker_model = talker_model  # kept alive; weights loaded at init
        self._config = config
        self._decoder = None  # TODO: qwen_megakernel.Decoder instance
        self._synced = False  # TODO: KV handoff flag (prefill torch → megakernel)

    @classmethod
    def from_talker(
        cls, talker_model: Qwen3TTSTalkerModel, config: Qwen3TTSTalkerConfig
    ) -> MegakernelTalkerDecoderBackend:
        # TODO: lazy-import qwen_megakernel; load talker-shaped weights from talker_model.state_dict()
        return cls(talker_model, config)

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
        # TODO: always delegate to TorchTalkerDecoderBackend.prefill (megakernel is single-token only)
        raise NotImplementedError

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
        # TODO: on first call if not self._synced: copy KV from past_key_values into megakernel cache
        # TODO: self._decoder.forward_embed(inputs_embeds, position=...)  # (B, 1, 1024) in
        # TODO: h = self._decoder.last_hidden.view(1, 1, -1)  # (B, 1, 1024) out
        # TODO: return BackendOutput(last_hidden=h, past_key_values=None)
        raise NotImplementedError


def build_talker_decoder_backend(
    config: Qwen3TTSTalkerConfig,
    talker_model: Qwen3TTSTalkerModel,
) -> TalkerDecoderBackend:
    """Factory: config.decoder_backend selects implementation."""
    if config.decoder_backend == "megakernel":
        return MegakernelTalkerDecoderBackend.from_talker(talker_model, config)
    return TorchTalkerDecoderBackend(talker_model)
