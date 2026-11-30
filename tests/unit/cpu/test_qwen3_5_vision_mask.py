from types import SimpleNamespace

import torch

from optimum.rbln.transformers.models.qwen3_5.configuration_qwen3_5 import RBLNQwen3_5VisionModelConfig
from optimum.rbln.transformers.models.qwen3_5.modeling_qwen3_5 import RBLNQwen3_5VisionModel


def test_a_fresh_compile_declares_and_reads_back_one_row():
    """What _update_rbln_config compiles and what _pad_hidden_states feeds must agree."""
    buckets = [5120, 16384]
    rbln_config = RBLNQwen3_5VisionModelConfig(max_seq_len=buckets, batch_size=1)
    RBLNQwen3_5VisionModel._update_rbln_config(
        model_config=SimpleNamespace(hidden_size=1152, num_heads=16), rbln_config=rbln_config
    )

    model = RBLNQwen3_5VisionModel.__new__(RBLNQwen3_5VisionModel)
    model.rbln_config = rbln_config
    for bucket in buckets:
        _, _, mask, valid_len = model._pad_hidden_states(
            torch.randn(8, 1152), (torch.randn(8, 4), torch.randn(8, 4)), bucket
        )
        assert mask.shape == (1, 1, 1, bucket)
        # Key padding: the 8 real patches stay visible, every padded key is masked out.
        assert valid_len == 8
        assert torch.all(mask[..., :valid_len] == 1)
        assert torch.all(mask[..., valid_len:] == 0)
