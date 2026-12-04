from pathlib import Path

import pytest
from huggingface_hub import constants

from optimum.rbln.transformers.utils.rbln_quantization import load_weight_files


SHA = "a" * 40
WEIGHTS = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]


def _cache(root: Path, files: list[str]) -> Path:
    """A Hub cache holding `org/model` at `main`, as huggingface_hub lays it out."""
    repo = root / "models--org--model"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(SHA)
    for name in files:
        path = repo / "snapshots" / SHA / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    return repo / "snapshots" / SHA


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)


def test_offline_reads_the_cached_weights(tmp_path, offline):
    snapshot = _cache(tmp_path, [*WEIGHTS, "config.json"])

    found = load_weight_files("org/model", cache_dir=str(tmp_path))

    assert found == [str(snapshot / name) for name in WEIGHTS]


@pytest.mark.parametrize(
    ("keywords", "expected"),
    [
        pytest.param(["original"], WEIGHTS, id="subfolder"),
        pytest.param(["00001-of"], ["model-00002-of-00002.safetensors", "original/model.safetensors"], id="file-name"),
        pytest.param(
            None,
            ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "original/model.safetensors"],
            id="none",
        ),
    ],
)
def test_an_exception_keyword_drops_every_path_that_contains_it(tmp_path, offline, keywords, expected):
    snapshot = _cache(tmp_path, [*WEIGHTS, "original/model.safetensors"])

    found = load_weight_files("org/model", cache_dir=str(tmp_path), exception_keywords=keywords)

    assert found == [str(snapshot / name) for name in expected]


def test_a_cache_without_weights_is_an_error(tmp_path, offline):
    _cache(tmp_path, ["config.json"])

    with pytest.raises(FileNotFoundError, match="No safetensors files found"):
        load_weight_files("org/model", cache_dir=str(tmp_path))


def test_a_local_directory_is_read_as_it_is(tmp_path):
    for name in [*WEIGHTS, "original/model.safetensors"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"")

    found = load_weight_files(str(tmp_path), exception_keywords=["original"])

    assert sorted(found) == [str(tmp_path / name) for name in WEIGHTS]
