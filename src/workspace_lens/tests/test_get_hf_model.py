"""``get_hf_model`` loads an MXFP4 checkpoint (gpt-oss) dequantized to bf16, so every
fit and eval sees the same bf16 ``GptOssExperts`` whatever the GPU and the installed
kernels; other checkpoints get no quantization config."""

from __future__ import annotations

from pathlib import Path

import pytest

import workspace_lens
from workspace_lens.tests.tiny_gptoss import tiny_gptoss_config


class _StopLoad(Exception):
    pass


def _captured_from_pretrained_kwargs(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path, **kwargs
) -> dict:
    captured: dict = {}

    def fake_from_pretrained(name, **from_pretrained_kwargs):
        captured.update(from_pretrained_kwargs)
        raise _StopLoad

    monkeypatch.setattr(
        workspace_lens.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained
    )
    with pytest.raises(_StopLoad):
        workspace_lens.get_hf_model(str(model_dir), **kwargs)
    return captured


def test_mxfp4_checkpoint_is_loaded_dequantized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = tiny_gptoss_config()
    config.quantization_config = {"quant_method": "mxfp4", "modules_to_not_convert": []}
    config.save_pretrained(tmp_path)
    kwargs = _captured_from_pretrained_kwargs(monkeypatch, tmp_path, attn_implementation="eager")
    quantization_config = kwargs["quantization_config"]
    assert type(quantization_config).__name__ == "Mxfp4Config" and quantization_config.dequantize


def test_unquantized_checkpoint_gets_no_quantization_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tiny_gptoss_config().save_pretrained(tmp_path)
    kwargs = _captured_from_pretrained_kwargs(monkeypatch, tmp_path)
    assert "quantization_config" not in kwargs


def test_an_explicit_quantization_config_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = tiny_gptoss_config()
    config.quantization_config = {"quant_method": "mxfp4"}
    config.save_pretrained(tmp_path)
    sentinel = object()
    kwargs = _captured_from_pretrained_kwargs(monkeypatch, tmp_path, quantization_config=sentinel)
    assert kwargs["quantization_config"] is sentinel
