from diffusers import AutoencoderKL
from huggingface_hub import constants

from optimum.rbln import RBLNAutoencoderKL


def test_offline_loads_a_sharded_diffusers_checkpoint_from_the_cache(tmp_path, monkeypatch):
    sha = "a" * 40
    repo = tmp_path / "models--org--model"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(sha)
    tiny = AutoencoderKL(block_out_channels=(8,), norm_num_groups=8, latent_channels=2, layers_per_block=1)
    tiny.save_pretrained(repo / "snapshots" / sha / "vae", max_shard_size="10KB")
    assert len(list((repo / "snapshots" / sha / "vae").glob("*.safetensors"))) > 1
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)

    model = RBLNAutoencoderKL.get_pytorch_model("org/model", cache_dir=str(tmp_path), subfolder="vae")

    assert model.config.latent_channels == 2
