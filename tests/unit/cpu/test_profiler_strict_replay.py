import json
import os
from pathlib import Path

import pytest
import rebel
from transformers import Gemma3TextConfig, LlamaConfig, Qwen3_5TextConfig, SiglipVisionConfig, T5Config

from optimum.rbln import (
    RBLNAutoencoderKLCogVideoX,
    RBLNAutoencoderKLCogVideoXConfig,
    RBLNCogVideoXPipeline,
    RBLNCosmos2_5_PredictBasePipeline,
    RBLNCosmos2_5_TransferPipeline,
    RBLNCosmos2TextToImagePipeline,
    RBLNCosmos2VideoToWorldPipeline,
    RBLNCosmosSafetyChecker,
    RBLNCosmosTextToWorldPipeline,
    RBLNGemma3ForCausalLMConfig,
    RBLNGemma3ForConditionalGeneration,
    RBLNGemma3ForConditionalGenerationConfig,
    RBLNLlamaForCausalLM,
    RBLNLlamaForCausalLMConfig,
    RBLNQwen3_5ForCausalLM,
    RBLNQwen3_5ForCausalLMConfig,
    RBLNSiglipVisionModelConfig,
    RBLNT5EncoderModelConfig,
)
from optimum.rbln.configuration_utils import RBLNCompileConfig
from optimum.rbln.utils import profiler as profiler_utils


STRICT_REPLAY = "RBLN_PROFILER_STRICT_REPLAY"


class FirstRuntime(Exception):
    """Stops a load at its first runtime, with the RBLN_PROFILER_STRICT_REPLAY value that rebel reads there."""


@pytest.fixture(autouse=True)
def stop_at_first_runtime(monkeypatch):
    monkeypatch.delenv(STRICT_REPLAY, raising=False)
    monkeypatch.delenv("RBLN_PROFILER", raising=False)

    def create_runtime(compiled_model, **kwargs):
        raise FirstRuntime(compiled_model.parent.name, os.environ.get(STRICT_REPLAY))

    monkeypatch.setattr(rebel, "RBLNCompiledModel", Path)
    monkeypatch.setattr(rebel, "Runtime", create_runtime)


def cache_meta(layer_type):
    return {
        "name": "state",
        "layer_index": 0,
        "shape": [1],
        "dtype": "float32",
        "layer_type": layer_type,
        "is_auto": False,
    }


def save(path, rbln_config, graphs, hf_config=None):
    # A compiled model directory with empty graph files.
    path.mkdir(parents=True, exist_ok=True)
    rbln_config.set_compile_cfgs(
        [RBLNCompileConfig(compiled_model_name=name, input_info=[("input", [1], "float32")]) for name in graphs]
    )
    rbln_config.save(path)
    for name in graphs:
        (path / f"{name}.rbln").touch()
    if hf_config is not None:
        hf_config.save_pretrained(path)


def first_runtime(load):
    with pytest.raises(FirstRuntime) as runtime:
        load()
    return runtime.value.args


@pytest.mark.parametrize(
    ("layer_type", "profile", "preset", "expected"),
    [
        ("full_attention", "argument", None, None),
        ("sliding_attention", "argument", None, "1"),
        ("linear_attention", "argument", None, "1"),
        ("sliding_attention", "env", None, "1"),
        ("sliding_attention", "off", None, None),
        ("sliding_attention", "argument", "0", "0"),
    ],
)
def test_decoder_load(tmp_path, monkeypatch, layer_type, profile, preset, expected):
    if profile == "env":
        monkeypatch.setenv("RBLN_PROFILER", "1")
    if preset is not None:
        monkeypatch.setenv(STRICT_REPLAY, preset)
    if layer_type == "linear_attention":
        model_cls, config_cls, hf_config = RBLNQwen3_5ForCausalLM, RBLNQwen3_5ForCausalLMConfig, Qwen3_5TextConfig()
    else:
        model_cls, config_cls, hf_config = RBLNLlamaForCausalLM, RBLNLlamaForCausalLMConfig, LlamaConfig()
    save(tmp_path, config_cls(cache_metas=[cache_meta(layer_type)], phases=["prefill"]), ["prefill"], hf_config)

    runtime = first_runtime(
        lambda: model_cls.from_pretrained(tmp_path, export=False, rbln_activate_profiler=profile == "argument")
    )
    assert runtime == (tmp_path.name, expected)


def test_export_decides_before_runtime(tmp_path):
    # After compile, `from_model` passes the finished config and the compiled graphs to `_from_pretrained`.
    rbln_config = RBLNLlamaForCausalLMConfig(
        cache_metas=[cache_meta("sliding_attention")], phases=["prefill"], activate_profiler=True
    )
    save(tmp_path, rbln_config, ["prefill"])

    runtime = first_runtime(
        lambda: RBLNLlamaForCausalLM._from_pretrained(
            model_id=tmp_path,
            config=LlamaConfig(),
            model_save_dir=tmp_path,
            rbln_config=rbln_config,
            rbln_compiled_models={"prefill": tmp_path / "prefill.rbln"},
        )
    )
    assert runtime == (tmp_path.name, "1")


def test_load_after_profiler_started(tmp_path, monkeypatch):
    # rebel read the variable at an earlier profiled runtime, and does not read it again.
    monkeypatch.setattr(rebel.profiler, "is_activated", lambda: True)
    warnings = []
    monkeypatch.setattr(profiler_utils.logger, "warning_once", warnings.append)
    rbln_config = RBLNLlamaForCausalLMConfig(cache_metas=[cache_meta("sliding_attention")], phases=["prefill"])
    save(tmp_path, rbln_config, ["prefill"], LlamaConfig())

    runtime = first_runtime(
        lambda: RBLNLlamaForCausalLM.from_pretrained(tmp_path, export=False, rbln_activate_profiler=True)
    )
    assert runtime == (tmp_path.name, None)
    # `warning_once` prints each distinct message one time.
    assert len(set(warnings)) == 1
    assert STRICT_REPLAY in warnings[0]


def test_load_without_runtimes(tmp_path):
    save(tmp_path, RBLNAutoencoderKLCogVideoXConfig(), ["decoder_0", "decoder_n"])
    (tmp_path / "config.json").write_text("{}")

    RBLNAutoencoderKLCogVideoX.from_pretrained(
        tmp_path, export=False, rbln_create_runtimes=False, rbln_activate_profiler=True
    )
    assert STRICT_REPLAY not in os.environ


@pytest.mark.parametrize(("profile", "expected"), [(True, "1"), (False, None)])
def test_composite_load_decides_before_first_submodule(tmp_path, profile, expected):
    # The vision tower creates the first runtime. Only the language model has a sliding window.
    vision_tower = RBLNSiglipVisionModelConfig()
    language_model = RBLNGemma3ForCausalLMConfig(cache_metas=[cache_meta("sliding_attention")], phases=["prefill"])
    save(tmp_path / "vision_tower", vision_tower, ["compiled_model"], SiglipVisionConfig())
    save(tmp_path / "language_model", language_model, ["prefill"], Gemma3TextConfig())
    rbln_config = RBLNGemma3ForConditionalGenerationConfig(vision_tower=vision_tower, language_model=language_model)
    save(tmp_path, rbln_config, ["compiled_model"])

    runtime = first_runtime(
        lambda: RBLNGemma3ForConditionalGeneration.from_pretrained(
            tmp_path, export=False, rbln_activate_profiler=profile
        )
    )
    assert runtime == ("vision_tower", expected)


@pytest.mark.parametrize(("profile", "expected"), [(True, "1"), (False, None)])
def test_pipeline_load_decides_before_first_submodule(tmp_path, profile, expected):
    # The text encoder creates the first runtime. Only the VAE has a temporal cache.
    index = {
        "text_encoder": ["optimum.rbln", "RBLNT5EncoderModel"],
        "transformer": ["optimum.rbln", "RBLNCogVideoXTransformer3DModel"],
        "vae": ["optimum.rbln", "RBLNAutoencoderKLCogVideoX"],
    }
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    save(tmp_path / "text_encoder", RBLNT5EncoderModelConfig(), ["compiled_model"], T5Config())

    runtime = first_runtime(
        lambda: RBLNCogVideoXPipeline.from_pretrained(str(tmp_path), export=False, rbln_activate_profiler=profile)
    )
    assert runtime == ("text_encoder", expected)


@pytest.mark.parametrize(
    ("pipeline_cls", "expected"),
    [
        (RBLNCosmos2TextToImagePipeline, "1"),
        (RBLNCosmos2VideoToWorldPipeline, "1"),
        (RBLNCosmos2_5_PredictBasePipeline, "1"),
        (RBLNCosmos2_5_TransferPipeline, "1"),
        # The Cosmos VAE has no temporal cache.
        (RBLNCosmosTextToWorldPipeline, None),
    ],
)
def test_cosmos_export_decides_before_safety_checker(monkeypatch, pipeline_cls, expected):
    # The Cosmos loader creates the safety checker before it calls the pipeline loader.
    def create_safety_checker(self, **kwargs):
        raise FirstRuntime("safety_checker", os.environ.get(STRICT_REPLAY))

    monkeypatch.setattr(RBLNCosmosSafetyChecker, "__init__", create_safety_checker)

    runtime = first_runtime(lambda: pipeline_cls.from_pretrained("unused", export=True, rbln_activate_profiler=True))
    assert runtime == ("safety_checker", expected)
