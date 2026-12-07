# Copyright 2026 Rebellions Inc. All rights reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any

import torch


# Modules whose forward (or a method it calls) is a nested compile region carry this class
# attribute, so a compile path can tell whether a wrapped model has any region at all.
NESTED_REGION_MARKER = "_is_nested_compile_region"


def has_nested_compile_region(model: torch.nn.Module) -> bool:
    return any(getattr(module, NESTED_REGION_MARKER, False) for module in model.modules())


class NestedCompileRegionMixin(torch.nn.Module):
    """Preserve a forward call as a nested region through module cloning and export."""

    _is_nested_compile_region = True

    @torch.compiler.nested_compile_region
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return super().forward(*args, **kwargs)
