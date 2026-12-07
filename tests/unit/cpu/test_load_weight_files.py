from huggingface_hub import constants

from optimum.rbln.transformers.utils.rbln_quantization import load_weight_files


def test_offline_reads_the_cached_weights_without_excluded_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    sha = "a" * 40
    repo = tmp_path / "models--org--model"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(sha)
    snapshot = repo / "snapshots" / sha
    for name in [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "original/model.safetensors",
        "config.json",
    ]:
        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
        (snapshot / name).write_bytes(b"")

    found = load_weight_files("org/model", cache_dir=str(tmp_path), exception_keywords=["original"])

    assert found == [
        str(snapshot / "model-00001-of-00002.safetensors"),
        str(snapshot / "model-00002-of-00002.safetensors"),
    ]
