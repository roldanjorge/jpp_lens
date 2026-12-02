"""LRP surgery on the tiny gpt-oss fixture (the ``r+experts`` preset).

Pinned here: the exact patch set (the residual-stream ``GptOssRMSNorm``s and every
``GptOssExperts``; attention with its sinks, the routers and the MoE blocks stock); the
presets that do not fit gpt-oss refuse it; every rule of the preset is value-exact against
the stock eager loop (fp32 and bf16, top-2 and all experts hit, and with the clamps
binding); the identity rule and the half rule act on the right factors of the
``(up + 1) * gate * sigmoid(alpha * gate)`` expert; the router weights get no gradient;
the attention sinks keep theirs; the MXFP4 experts class is refused."""

from __future__ import annotations

import dataclasses

import pytest
import torch as t

from workspace_lens.lrp.lrp import LrpRuleConfig, apply_lrp_rules, lrp_rule_config_for_mode
from workspace_lens.tests.tiny_gptoss import (
    TINY_GPTOSS_NUM_LAYERS,
    build_tiny_gptoss,
    last_hidden_state_BSN,
    random_tiny_gptoss_input_ids,
)

R_EXPERTS = lrp_rule_config_for_mode("r+experts")
NUM_LAYERS = TINY_GPTOSS_NUM_LAYERS


@pytest.fixture(scope="module")
def tiny_gptoss():
    return build_tiny_gptoss()


@pytest.fixture(scope="module")
def input_ids_Int_1S() -> t.Tensor:
    return random_tiny_gptoss_input_ids()


def test_r_experts_preset_flags():
    assert (R_EXPERTS.ln_rule, R_EXPERTS.identity_rule, R_EXPERTS.half_rule) == (True, True, True)
    assert R_EXPERTS.routed_experts and R_EXPERTS.router_detach
    assert not R_EXPERTS.shared_gate_detach and R_EXPERTS.shared_expert_scale == 1.0
    assert not R_EXPERTS.mhc_detach and R_EXPERTS.shared_expert_forward_scale == 1.0


def test_patch_set_is_exactly_the_residual_norms_and_the_routed_experts(tiny_gptoss):
    with apply_lrp_rules(tiny_gptoss, R_EXPERTS) as report:
        pass
    expected_norms = {"model.norm"} | {
        f"model.layers.{i}.{norm}"
        for i in range(NUM_LAYERS)
        for norm in ("input_layernorm", "post_attention_layernorm")
    }
    assert set(report.ln_rule) == expected_norms
    assert set(report.moe_experts) == {f"model.layers.{i}.mlp.experts" for i in range(NUM_LAYERS)}
    assert report.mlp_rule == [] and report.moe_gates == [] and report.mhc == []
    assert report.shared_expert_forward_scale == []
    patched = [name for names in report.patched_names().values() for name in names]
    assert not any(
        "self_attn" in name.split(".") for name in patched
    )  # attention (and sinks) stock


@pytest.mark.parametrize(
    ("mode", "family"),
    [("rlens", "identity_rule/half_rule"), ("r+moe", "shared_gate_detach/shared_expert_scale")],
)
def test_presets_for_other_architectures_refuse_gptoss(tiny_gptoss, mode, family):
    """``rlens`` has no dense MLP to patch on gpt-oss and ``r+moe`` no shared expert: both would
    silently fit standard gradients for a rule they name, so the per-family guard refuses them."""
    with pytest.raises(RuntimeError, match=family.replace("+", r"\+")):
        with apply_lrp_rules(tiny_gptoss, lrp_rule_config_for_mode(mode)):
            pass


@pytest.mark.parametrize("num_experts_per_tok", [2, 4])
@pytest.mark.parametrize("dtype", [t.float32, t.bfloat16])
def test_r_experts_is_bit_exact_against_the_stock_eager_loop(
    input_ids_Int_1S, num_experts_per_tok, dtype
):
    """Every rule of the preset only detaches or halves: the patched loop runs the stock ops in
    the stock order, so the final residual is bit-identical (top-2 leaves some experts unhit at
    some tokens; top-4 hits every expert)."""
    model = build_tiny_gptoss(seed=3, num_experts_per_tok=num_experts_per_tok).to(dtype)
    stock_BSN = last_hidden_state_BSN(model, input_ids_Int_1S)
    with apply_lrp_rules(model, R_EXPERTS):
        patched_BSN = last_hidden_state_BSN(model, input_ids_Int_1S)
    assert patched_BSN.dtype == dtype and t.equal(patched_BSN, stock_BSN)


def test_expert_loop_reproduces_the_clamps_where_they_bind(input_ids_Int_1S):
    """With ``limit`` lowered until both clamps bind, the patched loop still matches the stock
    output bit for bit. At the default limit (7) the fixture never clamps, so this is the test
    that would catch a missing or misplaced clamp."""
    model = build_tiny_gptoss(seed=13)
    limit = 0.3
    binds = 0

    def count_binding_clamps(module, args, output):
        nonlocal binds
        hidden_states = args[0]
        with t.no_grad():
            gate_up = (
                t.einsum("th,ehc->etc", hidden_states, module.gate_up_proj)
                + module.gate_up_proj_bias[:, None]
            )
            binds += int(
                (gate_up[..., ::2] > limit).sum() + (gate_up[..., 1::2].abs() > limit).sum()
            )

    handles = []
    for layer in model.model.layers:
        layer.mlp.experts.limit = limit
        handles.append(layer.mlp.experts.register_forward_hook(count_binding_clamps))
    try:
        stock_BSN = last_hidden_state_BSN(model, input_ids_Int_1S)
    finally:
        for handle in handles:
            handle.remove()
    assert binds > 0
    with apply_lrp_rules(model, R_EXPERTS):
        patched_BSN = last_hidden_state_BSN(model, input_ids_Int_1S)
    assert t.equal(stock_BSN, patched_BSN)


def _expert_input_gradient(experts, x_TN: t.Tensor, config: LrpRuleConfig) -> t.Tensor:
    """d(sum of the experts' output)/dx on a one-expert, top-1 module (routing weight 1)."""
    container = t.nn.ModuleDict({"experts": experts})
    indices_TK = t.zeros(x_TN.shape[0], 1, dtype=t.long)
    weights_TK = t.ones(x_TN.shape[0], 1)
    x_TN = x_TN.clone().requires_grad_(True)
    with apply_lrp_rules(container, config):
        experts(x_TN, indices_TK, weights_TK).sum().backward()
    return x_TN.grad


def test_identity_and_half_rules_act_on_the_documented_factors():
    """Against a hand-written backward on one expert: under the identity rule the gate factor
    is ``sigmoid(alpha * gate)`` held constant; under the half rule the gradient of
    ``(up + 1) * glu`` is halved; the clamps zero the gradient where they bind."""
    model = build_tiny_gptoss(seed=5, num_local_experts=1, num_experts_per_tok=1)
    experts = model.model.layers[0].mlp.experts
    experts.limit = 1.0  # some clamps bind
    x_TN = t.randn(6, experts.hidden_size, generator=t.Generator().manual_seed(6))

    def reference_gradient(identity: bool, half: bool) -> t.Tensor:
        x = x_TN.clone().requires_grad_(True)
        gate_up = x @ experts.gate_up_proj[0] + experts.gate_up_proj_bias[0]
        gate = gate_up[..., ::2].clamp(max=experts.limit)
        up = gate_up[..., 1::2].clamp(min=-experts.limit, max=experts.limit)
        factor = t.sigmoid(gate * experts.alpha)
        glu = gate * (factor.detach() if identity else factor)
        product = (up + 1) * glu
        product = 0.5 * product + 0.5 * product.detach() if half else product
        (product @ experts.down_proj[0] + experts.down_proj_bias[0]).sum().backward()
        return x.grad

    gate_up = x_TN @ experts.gate_up_proj[0] + experts.gate_up_proj_bias[0]
    assert (gate_up[..., ::2] > experts.limit).any() and (
        gate_up[..., 1::2].abs() > experts.limit
    ).any()
    base = LrpRuleConfig(routed_experts=True)
    for identity, half in [(False, False), (True, False), (False, True), (True, True)]:
        config = dataclasses.replace(base, identity_rule=identity, half_rule=half)
        got = _expert_input_gradient(experts, x_TN, config)
        assert t.allclose(got, reference_gradient(identity, half), rtol=1e-6, atol=1e-7), (
            identity,
            half,
        )
    # The rules change the gradient (else the test would pass with no rule applied).
    assert not t.allclose(
        _expert_input_gradient(experts, x_TN, base),
        _expert_input_gradient(experts, x_TN, dataclasses.replace(R_EXPERTS, ln_rule=False)),
    )


def _gradients(model, input_ids_Int_1S, config: LrpRuleConfig, parameters) -> list[t.Tensor]:
    for parameter in parameters:
        parameter.requires_grad_(True)
        parameter.grad = None
    try:
        with apply_lrp_rules(model, config):
            model(input_ids_Int_1S, use_cache=False).logits.float().pow(2).sum().backward()
        return [t.zeros_like(p) if p.grad is None else p.grad.clone() for p in parameters]
    finally:
        for parameter in parameters:
            parameter.requires_grad_(False)
            parameter.grad = None


@pytest.mark.parametrize("layer", [0, NUM_LAYERS - 1])
def test_router_detach_zeroes_the_router_gradient_and_keeps_the_experts(input_ids_Int_1S, layer):
    model = build_tiny_gptoss(seed=11)
    mlp = model.model.layers[layer].mlp
    parameters = [mlp.router.weight, mlp.router.bias, mlp.experts.down_proj]
    stock = _gradients(model, input_ids_Int_1S, LrpRuleConfig(), parameters)
    patched = _gradients(model, input_ids_Int_1S, R_EXPERTS, parameters)
    assert float(stock[0].norm()) > 0 and float(stock[1].norm()) > 0
    assert float(patched[0].norm()) == 0 and float(patched[1].norm()) == 0
    assert float(stock[2].norm()) > 0 and float(patched[2].norm()) > 0


def test_half_rule_halves_the_gate_up_gradient_at_the_last_block(input_ids_Int_1S):
    """At the last block the gradient arriving from the head is the same with and without the
    half rule (the forward is bit-exact and the LN rule is on in both arms), so the gate_up
    weight and bias gradients are exactly halved and the down gradients unchanged."""
    model = build_tiny_gptoss(seed=19)
    experts = model.model.layers[NUM_LAYERS - 1].mlp.experts
    parameters = [
        experts.gate_up_proj,
        experts.gate_up_proj_bias,
        experts.down_proj,
        experts.down_proj_bias,
    ]
    with_half = _gradients(model, input_ids_Int_1S, R_EXPERTS, parameters)
    without_half = _gradients(
        model, input_ids_Int_1S, dataclasses.replace(R_EXPERTS, half_rule=False), parameters
    )
    assert float(without_half[0].norm()) > 0
    for half, full in zip(with_half[:2], without_half[:2], strict=True):
        assert t.allclose(half, 0.5 * full, rtol=1e-6, atol=0)
    for half, full in zip(with_half[2:], without_half[2:], strict=True):
        assert t.allclose(half, full, rtol=1e-6, atol=0)


def test_attention_sinks_keep_their_standard_gradient(input_ids_Int_1S):
    """Attention is outside the RelP scope (nothing under ``self_attn`` is patched, pinned by the
    patch-set test): the sinks still receive a gradient under the preset in every layer, and
    the experts patcher with no rule on leaves the whole backward, sinks included, stock."""
    model = build_tiny_gptoss(seed=23)
    sinks = [layer.self_attn.sinks for layer in model.model.layers]
    patched = _gradients(model, input_ids_Int_1S, R_EXPERTS, sinks)
    assert all(float(grad.norm()) > 0 for grad in patched)
    stock = _gradients(model, input_ids_Int_1S, LrpRuleConfig(), sinks)
    loop_only = _gradients(model, input_ids_Int_1S, LrpRuleConfig(routed_experts=True), sinks)
    for stock_grad, loop_grad in zip(stock, loop_only, strict=True):
        assert t.equal(stock_grad, loop_grad)


def test_mxfp4_experts_are_refused():
    mock_mxfp4 = type("Mxfp4GptOssExperts", (t.nn.Module,), {})()
    container = t.nn.ModuleDict({"experts": mock_mxfp4})
    with pytest.raises(RuntimeError, match="dequantized"):
        with apply_lrp_rules(container, R_EXPERTS):
            pass


def test_context_exit_restores_the_stock_forward(tiny_gptoss, input_ids_Int_1S):
    stock_BSN = last_hidden_state_BSN(tiny_gptoss, input_ids_Int_1S)
    with apply_lrp_rules(tiny_gptoss, R_EXPERTS):
        pass
    assert all("forward" not in module.__dict__ for module in tiny_gptoss.modules())
    assert t.equal(last_hidden_state_BSN(tiny_gptoss, input_ids_Int_1S), stock_BSN)
