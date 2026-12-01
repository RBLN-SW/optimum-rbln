from types import SimpleNamespace

import torch

from optimum.rbln.transformers.models.decoderonly.decoderonly_runtime_utils import (
    RBLNDecoderOnlyChunkedMultimodalPrefillMixin,
)


TEXT, IMAGE = 0, 1


class _Planner(RBLNDecoderOnlyChunkedMultimodalPrefillMixin):
    def __init__(self, **config):
        self.rbln_config = SimpleNamespace(
            use_image_prefill=True, prefill_chunk_size=256, image_prefill_chunk_size=256, **config
        )


def _token_types(*runs):
    return torch.cat([torch.full((length,), kind, dtype=torch.long) for kind, length in runs]).unsqueeze(0)


TOKEN_TYPES = _token_types((TEXT, 900), (IMAGE, 200), (TEXT, 300))


def _plan(**config):
    return _Planner(**config)._plan_prefill_chunks(TOKEN_TYPES, TOKEN_TYPES.shape[1])


def test_image_chunk_moves_to_the_next_block_edge():
    plan, padded, _ = _plan(kvcache_block_size=1024)

    assert [chunk["padded_before"] for chunk in plan] == [0, 0, 0, 0, 124, 124, 124]
    assert padded == 124


def test_no_chunk_straddles_a_block_edge():
    plan, _, _ = _plan(kvcache_block_size=1024)

    for chunk in plan:
        start = chunk["step"] + chunk["padded_before"]
        assert start // 1024 == (start + chunk["chunk_size"] - 1) // 1024


def test_planner_reads_the_block_size_not_the_partition_len():
    assert _plan(kvcache_block_size=1024, kvcache_partition_len=2048) == _plan(
        kvcache_block_size=1024, kvcache_partition_len=1024
    )


def test_single_block_needs_no_padding():
    _, padded, _ = _plan(kvcache_block_size=4096, kvcache_partition_len=None)

    assert padded == 0
