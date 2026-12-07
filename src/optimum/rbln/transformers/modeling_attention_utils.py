from typing import TYPE_CHECKING

import rebel
import torch

from ..utils.logging import get_logger
from ..utils.runtime_utils import parse_byte_size, resolve_npu_or_none
from .device_kv_cache import (
    cache_requests,
    cache_shards,
    fit_cache_blocks,
)


if TYPE_CHECKING:
    from .models.decoderonly.configuration_decoderonly import RBLNDecoderOnlyModelConfig


logger = get_logger()


def set_default_values(
    attn_impl: str | None = None,
    kvcache_block_size: int | None = None,
    max_seq_len: int | None = None,
    prefill_chunk_size: int | None = None,
    npu: str | None = None,
) -> tuple[str, int | None, int]:
    if attn_impl is None:
        attn_impl = "eager"

    npu = resolve_npu_or_none(npu)

    if prefill_chunk_size is None:
        # RBLN-CR NPUs use a larger prefill chunk for better prefill performance.
        prefill_chunk_size = 512 if "RBLN-CR" in (npu or "") else 128
    if prefill_chunk_size <= 0:
        raise ValueError("`prefill_chunk_size` must be a positive integer.")

    if kvcache_block_size is None:
        if attn_impl == "flash_attn":
            raise ValueError("`kvcache_block_size` must be set when `attn_impl` is 'flash_attn'.")
        kvcache_block_size = max_seq_len
    elif attn_impl == "eager" and kvcache_block_size != max_seq_len:
        attn_impl = "flash_attn"
        logger.warning(
            f"`kvcache_block_size` ({kvcache_block_size}) differs from `max_seq_len` ({max_seq_len}), so the KV "
            "cache spans several blocks, which only flash attention supports. "
            "`attn_impl` has been automatically switched to 'flash_attn'."
        )

    return attn_impl, kvcache_block_size, prefill_chunk_size


def validate_attention_method(
    attn_impl: str,
    kvcache_block_size: int,
    max_seq_len: int,
) -> None:
    if attn_impl not in ["eager", "flash_attn"]:
        raise ValueError(f"Unknown `attn_impl` : {attn_impl}. (Available : 'eager', 'flash_attn`)")

    if kvcache_block_size is not None:
        if attn_impl == "eager" and kvcache_block_size != max_seq_len:
            raise ValueError(
                f" When using 'eager attention', the `kvcache_block_size` ({kvcache_block_size})  "
                f"must always be set equal to the `max_seq_len` {max_seq_len}."
            )

        if max_seq_len % kvcache_block_size != 0:
            raise ValueError(
                f"`max_seq_len` ({max_seq_len}) must be a multiple of `kvcache_block_size` ({kvcache_block_size}). "
                "Please adjust either value to meet this requirement."
            )


def validate_sliding_window(rbln_config: "RBLNDecoderOnlyModelConfig") -> None:
    if rbln_config.cache_impl == "sliding_window" and rbln_config.use_attention_mask:
        raise ValueError("`use_attention_mask` must be set to False when `cache_impl` is set to 'sliding_window'.")


def _resolve_memory_budget(value: int | float | str, total: int) -> int:
    if isinstance(value, str) and value.strip().endswith("%"):
        value = float(value.strip()[:-1]) / 100
    if isinstance(value, float):
        if not 0 < value <= 1:
            raise ValueError(f"memory_budget fraction must be in (0, 1], got {value!r}.")
        return int(total * value)
    budget = parse_byte_size(value)
    if budget > total:
        raise ValueError(f"memory_budget ({budget} bytes) exceeds the NPU's available DRAM ({total} bytes).")
    return budget


class RBLNDecoderOnlyFlashAttentionMixin:
    @classmethod
    def estimate_num_kvcache_blocks(
        cls,
        compiled_models: list[rebel.RBLNCompiledModel],
        rbln_config: "RBLNDecoderOnlyModelConfig",
        device: torch.device,
    ) -> int:
        shards = cache_shards(compiled_models, rbln_config)
        stats = torch.rbln.mem_get_info_per_chiplet(device)
        room = {}
        for node, chiplet in cache_requests(shards, rbln_config, 1):
            prefix = f"npu.{node}.chiplet.{chiplet}"
            available = stats[f"{prefix}.free"]
            if rbln_config.memory_budget is not None:
                total = stats[f"npu.{node}.total"]
                budget = _resolve_memory_budget(rbln_config.memory_budget, total)
                limit = budget * stats[f"{prefix}.total"] // total
                available = min(available, limit - stats[f"{prefix}.used"])
            room[node, chiplet] = available
        return fit_cache_blocks(shards, rbln_config, room)
