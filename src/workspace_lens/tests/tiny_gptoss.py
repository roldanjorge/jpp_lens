"""A tiny CPU-only gpt-oss model for the LRP tests.

Builds a real ``GptOssForCausalLM`` from a shrunk config, so the exact module classes
of gpt-oss-20b exercise the patchers: ``GptOssRMSNorm`` (residual-stream norms, kept
in fp32 by the real checkpoint), ``GptOssExperts`` (interleaved gate/up with biases,
the clamped ``gate * sigmoid(alpha * gate)`` activation and the ``(up + 1)`` product),
``GptOssTopKRouter`` (softmax over the top-k logits) and ``GptOssAttention`` with its
per-head attention sinks. Eager attention (gpt-oss has no SDPA path) and the eager
experts loop, alternating sliding and full attention layers as the real model does.
"""

from __future__ import annotations

import torch as t
from transformers import GptOssConfig, GptOssForCausalLM

from workspace_lens.tests.tiny_gemma_olmo import _randomly_initialised
from workspace_lens.tests.tiny_qwen import TINY_QWEN_VOCAB_SIZE

TINY_GPTOSS_VOCAB_SIZE = TINY_QWEN_VOCAB_SIZE
TINY_GPTOSS_NUM_LAYERS = 4
TINY_GPTOSS_HIDDEN_SIZE = 32


def tiny_gptoss_config(*, num_local_experts: int = 4, num_experts_per_tok: int = 2) -> GptOssConfig:
    return GptOssConfig(
        vocab_size=TINY_GPTOSS_VOCAB_SIZE,
        hidden_size=TINY_GPTOSS_HIDDEN_SIZE,
        intermediate_size=24,
        num_hidden_layers=TINY_GPTOSS_NUM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=num_local_experts,
        num_experts_per_tok=num_experts_per_tok,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"] * (TINY_GPTOSS_NUM_LAYERS // 2),
        max_position_embeddings=128,
        attn_implementation="eager",
        experts_implementation="eager",
        use_cache=False,
        tie_word_embeddings=False,
    )


def build_tiny_gptoss(seed: int = 0, **config_kwargs) -> GptOssForCausalLM:
    """A randomly initialised tiny gpt-oss in fp32, eval mode, no grad on the parameters.

    The stock init leaves the expert biases at zero and the expert weights small (std 0.02),
    so the experts would be nearly linear. Here the expert weights and biases, the router and
    the sinks get unit-scale random values, so the activation's curvature, the routing and the
    sinks all matter in the forward (the clamps bind only when a test lowers ``limit``)."""
    model = _randomly_initialised(GptOssForCausalLM, tiny_gptoss_config(**config_kwargs), seed)
    generator = t.Generator().manual_seed(seed + 1000)
    with t.no_grad():
        for layer in model.model.layers:
            experts, router = layer.mlp.experts, layer.mlp.router
            fan_in, fan_mid = experts.hidden_size, experts.intermediate_size
            for parameter, scale in (
                (experts.gate_up_proj, fan_in**-0.5),
                (experts.gate_up_proj_bias, 0.5),
                (experts.down_proj, fan_mid**-0.5),
                (experts.down_proj_bias, 0.1),
                (router.weight, fan_in**-0.5),
                (router.bias, 0.5),
                (layer.self_attn.sinks, 1.0),
            ):
                parameter.copy_(scale * t.randn(parameter.shape, generator=generator))
    return model  # type: ignore[return-value]


def last_hidden_state_BSN(model, input_ids_Int_1S: t.Tensor) -> t.Tensor:
    """The final residual stream (after ``model.norm``), no grad."""
    with t.no_grad():
        return model.model(input_ids=input_ids_Int_1S, use_cache=False).last_hidden_state


def random_tiny_gptoss_input_ids(seed: int = 1, seq_len: int = 12) -> t.Tensor:
    generator = t.Generator().manual_seed(seed)
    return t.randint(0, TINY_GPTOSS_VOCAB_SIZE, (1, seq_len), generator=generator)
