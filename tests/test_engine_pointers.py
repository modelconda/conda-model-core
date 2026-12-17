from __future__ import annotations

import pytest

from conda_model_core import ensure
from conda_model_core.exceptions import PointerValidationError
from tests.helpers import file_entry
from tests.helpers import pointer as make_pointer

REVISION = "3" * 40
LAYOUT = {
    "tokenizer.json": "tokenizer/tokenizer.json",
    "tokenizer_config.json": "tokenizer/tokenizer_config.json",
    "config.json": "encoder/config.json",
}
PAYLOADS = {
    "model.safetensors": b"weights",
    "rl_agent_config.json": b"{}",
    "tokenizer.json": b'{"tok": 1}',
    "tokenizer_config.json": b'{"tokenizer_class": "PreTrainedTokenizerFast"}',
    "config.json": b'{"encoder": 1}',
}


def _pointer(**overrides) -> dict:
    defaults = {
        "model_id": "decision-model",
        "format": "safetensors",
        "quant": "f16",
        "engine": "decision-engine",
        "task": "decision",
        "interface": "systemone/v1",
        "source_revision": REVISION,
        "weights_subpath": "",
        "files": [
            file_entry(name, PAYLOADS[name], revision=REVISION) for name in PAYLOADS
        ],
        "layout": dict(LAYOUT),
    }
    result = make_pointer(**defaults)
    result.update(overrides)
    return result


def test_pointer_accepts_layout_and_interface():
    pointer = ensure.validate_pointer(_pointer())

    assert ensure.validate_layout(pointer["layout"], list(PAYLOADS)) == {
        "model.safetensors": "model.safetensors",
        "rl_agent_config.json": "rl_agent_config.json",
        **LAYOUT,
    }


@pytest.mark.parametrize(
    "layout_,message",
    [
        ([], "layout must be an object"),
        ({"absent.json": "x/absent.json"}, "not a declared filename"),
        ({"config.json": ""}, "non-empty relative path"),
        ({"config.json": 3}, "non-empty relative path"),
        ({"config.json": "/abs/config.json"}, "one or two components"),
        ({"config.json": "a/b/config.json"}, "one or two components"),
        ({"config.json": "../config.json"}, "one relative path component"),
        ({"config.json": "encoder/.."}, "one relative path component"),
        ({"config.json": "encoder\\config.json"}, "one relative path component"),
        ({"config.json": "encoder/"}, "non-empty string"),
        (
            {
                "config.json": "tokenizer/tokenizer.json",
                **{"tokenizer.json": "tokenizer/tokenizer.json"},
            },
            "at the same path",
        ),
        ({"config.json": "rl_agent_config.json"}, "at the same path"),
        ({"config.json": "model.safetensors/config.json"}, "path as a directory"),
    ],
)
def test_pointer_rejects_an_unsafe_layout(layout_, message):
    with pytest.raises(PointerValidationError, match=message):
        ensure.validate_pointer(_pointer(layout=layout_))


@pytest.mark.parametrize("interface", ["", "  ", 1, None])
def test_pointer_rejects_a_blank_interface(interface):
    with pytest.raises(PointerValidationError, match="interface must be"):
        ensure.validate_pointer(_pointer(interface=interface))


def test_safetensors_pointer_may_not_declare_python_files():
    files = [
        *_pointer()["files"],
        dict(
            file_entry("config.json", PAYLOADS["config.json"], revision=REVISION),
            filename="rl_common.py",
        ),
    ]

    with pytest.raises(
        PointerValidationError, match="safetensors pointers must not declare"
    ):
        ensure.validate_pointer(_pointer(files=files))


def test_diffusers_pointer_may_not_declare_python_files():
    pointer = make_pointer(
        [file_entry("model_index.json", b"{}", revision=REVISION)],
        model_id="tiny-image",
        format="diffusers",
        quant="f32",
        engine="diffusers-engine",
        task="text-to-image",
        source_revision=REVISION,
        weights_subpath="",
    )
    pointer["files"].append(
        {
            "filename": "pipeline.py",
            "source_url": f"https://example.invalid/{REVISION}/pipeline.py",
            "source_sha256": "0" * 64,
            "size_bytes": 1,
        }
    )
    with pytest.raises(PointerValidationError, match="must not declare Python files"):
        ensure.validate_pointer(pointer)


def test_diffusers_pointer_with_layout_and_generation_validates():
    generation = {
        "num_inference_steps": 9,
        "guidance_scale": 0.0,
        "width": 64,
        "height": 64,
    }
    layout = {
        "transformer__diffusion_pytorch_model.safetensors": "transformer/diffusion_pytorch_model.safetensors",
        "text_encoder__model.safetensors": "text_encoder/model.safetensors",
        "scheduler__scheduler_config.json": "scheduler/scheduler_config.json",
        "transformer__config.json": "transformer/config.json",
        "text_encoder__config.json": "text_encoder/config.json",
    }
    pointer = make_pointer(
        [
            file_entry(name, b"{}", revision=REVISION)
            for name in ["model_index.json", *layout]
        ],
        model_id="tiny-image",
        format="diffusers",
        quant="f32",
        engine="diffusers-engine",
        task="text-to-image",
        source_revision=REVISION,
        weights_subpath="",
        layout=layout,
        generation=generation,
    )
    pointer = ensure.validate_pointer(pointer)

    assert pointer["generation"] == generation
    assert pointer["layout"] == layout


def test_pointer_cannot_declare_a_reference_token():
    revision = "2" * 40
    pointer = make_pointer(
        [
            file_entry("model.safetensors", b"weights", revision=revision),
            file_entry("config.json", b"{}", revision=revision),
        ],
        model_id="airllm-model",
        format="safetensors",
        quant="bf16",
        engine="airllm-engine",
        source_revision=revision,
        weights_subpath="",
    )
    pointer["files"][1]["filename"] = ".airllm-ref-" + "0" * 64

    with pytest.raises(PointerValidationError, match="layer-shard reference prefix"):
        ensure.validate_pointer(pointer)
