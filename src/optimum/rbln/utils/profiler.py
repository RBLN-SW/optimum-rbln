# Copyright 2025 Rebellions Inc. All rights reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import rebel.flags
import rebel.profiler

from .logging import get_logger


if TYPE_CHECKING:
    from ..configuration_utils import RBLNModelConfig


logger = get_logger(__name__)

STRICT_REPLAY_ENV = "RBLN_PROFILER_STRICT_REPLAY"


def _has_cache_layer(config: "RBLNModelConfig", layer_type: str) -> bool:
    return any(meta.layer_type == layer_type for meta in getattr(config, "cache_metas", ()))


# On ATOM, the profiler runs each op two times. If an op reads device state and writes it back in place, the
# second run reads the state that the first run wrote, and the output changes. Strict replay restores the state
# before the second run, but it copies the state for each op. These models have such state. A full attention KV
# cache is not a case, because its ops only write new positions.
STRICT_REPLAY_CASES: dict[str, Callable[["RBLNModelConfig"], bool]] = {
    # When the window is full, an op shifts the window and writes it back.
    "sliding window attention": lambda config: _has_cache_layer(config, "sliding_attention"),
    # An op updates the conv and recurrent states.
    "linear attention": lambda config: _has_cache_layer(config, "linear_attention"),
    # A later chunk updates the temporal conv cache that the chunk before it wrote.
    "video VAE": lambda config: config.rbln_model_cls_name in ("RBLNAutoencoderKLCogVideoX", "RBLNAutoencoderKLWan"),
}


def _iter_configs(config: "RBLNModelConfig") -> Iterator["RBLNModelConfig"]:
    yield config
    for name in config.submodules:
        submodule = getattr(config, name, None)
        # A submodule config that is still a dict has no model class yet.
        if submodule is not None and not isinstance(submodule, dict):
            yield from _iter_configs(submodule)


def enable_strict_replay_if_needed(rbln_config: "RBLNModelConfig") -> None:
    """Set `RBLN_PROFILER_STRICT_REPLAY=1` if a profiled model in `rbln_config` is in `STRICT_REPLAY_CASES`.

    rebel reads the variable when the process creates its first profiled runtime, and uses the value for all the
    profiled runtimes of the process. Thus, call this function with the config of the full workload, before the
    workload creates its first runtime. If the variable is already set, this function keeps the value.
    """
    if STRICT_REPLAY_ENV in os.environ:
        return
    for config in _iter_configs(rbln_config):
        if not config.create_runtimes or not (config.activate_profiler or rebel.flags.RBLN_PROFILER):
            continue
        for case, applies in STRICT_REPLAY_CASES.items():
            if not applies(config):
                continue
            if rebel.profiler.is_activated():
                logger.warning_once(
                    f"The {case} of {config.rbln_model_cls_name} needs {STRICT_REPLAY_ENV}=1, but the profiler "
                    f"started before without it, thus the profiled outputs can change. Set {STRICT_REPLAY_ENV}=1 "
                    "before the process creates its first profiled runtime."
                )
            else:
                os.environ[STRICT_REPLAY_ENV] = "1"
                logger.info(f"Set {STRICT_REPLAY_ENV}=1 for the {case} of {config.rbln_model_cls_name}.")
            return
