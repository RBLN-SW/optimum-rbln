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

import re
import threading
from typing import Any, ClassVar

import rebel
import torch


def runtime_cache_device(runtimes) -> torch.device:
    from torch_rbln._internal.rsd_utils import get_physical_device_ids

    groups = {
        tuple(rt._runtime_handle.get_context().get_first_user_device_ids(rt._compiled_model.get_num_devices()))
        for rt in runtimes
    }
    if len(groups) != 1:
        raise ValueError(f"All runtimes sharing device state must use the same device group, got {groups}.")
    devices = list(groups.pop())
    for index in range(torch.rbln.device_count()):
        if get_physical_device_ids(index) == devices:
            return torch.device("rbln", index)
    raise ValueError(
        f"No torch-rbln logical device maps to {devices}. Configure RBLN_DEVICE_MAP before importing torch."
    )


class BoundInputRuntime:
    """Pass the model's persistent device buffers to each invocation."""

    def __init__(self, runtime, tensors: dict[str, torch.Tensor]):
        self.runtime = runtime
        self.tensors = tensors
        names = [runtime._index_to_input_name[i] for i in sorted(runtime._index_to_input_name)]
        self._index_to_input_name = dict(enumerate(name for name in names if name not in tensors))

    def __getattr__(self, name):
        return getattr(self.runtime, name)

    def run(self, *args, **kwargs):
        if len(args) > len(self._index_to_input_name):
            raise TypeError("Too many positional inputs for the runtime.")
        inputs = {self._index_to_input_name[i]: arg for i, arg in enumerate(args)}
        return self.runtime.run(**inputs, **kwargs, **self.tensors)

    __call__ = run


def device_examples(cfg, is_state, tensors=None):
    if tensors is None:
        tensors = {}
    for name, shape, dtype in cfg.input_info:
        if is_state(name) and name not in tensors:
            tensors[name] = torch.empty(shape, dtype=getattr(torch, dtype), device="rbln")
    return cfg.get_dummy_inputs(static_tensors=tensors)


def bind_device_state(runtimes, configs, is_state):
    buffers = {}
    bound = []
    for rt, cfg in zip(runtimes, configs, strict=True):
        names = set(rt._index_to_input_name.values())
        tensors = {}
        fields = [(name, shape, dtype) for name, shape, dtype in cfg.input_info if name in names and is_state(name)]
        if not fields:
            bound.append(rt)
            continue
        device = runtime_cache_device([rt])
        for name, shape, dtype in fields:
            if name not in buffers:
                buffers[name] = torch.zeros(shape, dtype=getattr(torch, dtype), device=device)
            tensor = buffers[name]
            if tensor.device != device or tuple(shape) != tensor.shape or tensor.dtype != getattr(torch, dtype):
                raise ValueError(f"Incompatible device, shape or dtype for shared state {name}.")
            tensors[name] = tensor
        bound.append(BoundInputRuntime(rt, tensors))
    return bound


def _resolve_npu(npu: str | None = None) -> str:
    if npu is None:
        if not rebel.npu_is_available(0):
            raise RuntimeError("No NPU is available to get available DRAM size.")
        npu = rebel.get_npu_name(0)
    return npu


# Total device DRAM and the system DRAM reserved per chiplet, by NPU family.
def _dram_spec(npu: str) -> tuple[int, int]:
    if npu.startswith("RBLN-CR"):
        return 144 * 2**30, 1 * 2**30
    elif npu.startswith("RBLN-CA"):
        return 16 * 2**30, 288 * 2**20
    raise ValueError(f"Unknown npu name: {npu}")


def get_available_dram_per_chiplet(num_chiplets: int, npu: str | None = None) -> int:
    """
    Get the available DRAM per chiplet. Device DRAM is physically partitioned across
    chiplets, so an allocation pinned to a chiplet must fit within this amount, not the
    node total.

    Args:
        num_chiplets (`int`):
            Number of chiplets the device DRAM is split across.
        npu (`str | None`, *optional*):
            The NPU to get the available DRAM size. Resolved from the local device if None.

    Returns:
        int
            The available DRAM per chiplet in bytes.
    """
    npu = _resolve_npu(npu)
    dram_nbytes, sys_per_chiplet = _dram_spec(npu)
    return dram_nbytes // num_chiplets - sys_per_chiplet


_BYTE_UNITS = {"B": 1, "KB": 2**10, "MB": 2**20, "GB": 2**30, "TB": 2**40}


def parse_byte_size(value: int | str) -> int:
    """Parse a byte size given as an int (bytes) or a string like "10GB" / "512MB".

    Units are case-insensitive and binary (KB=2**10 ... TB=2**40). Returns a positive int of bytes.
    """
    if isinstance(value, bool):
        raise ValueError(f"Invalid byte size: {value!r}")
    if isinstance(value, int):
        nbytes = value
    elif isinstance(value, str):
        match = re.fullmatch(r"\s*(\d+)\s*([KMGT]?B)?\s*", value, re.IGNORECASE)
        if not match:
            raise ValueError(
                f"Invalid byte size {value!r}. Expected an integer optionally suffixed with "
                "B, KB, MB, GB, or TB (e.g. '10GB')."
            )
        unit = match.group(2)
        nbytes = int(match.group(1)) * (_BYTE_UNITS[unit.upper()] if unit else 1)
    else:
        raise ValueError(f"Invalid byte size type: {type(value).__name__}")
    if nbytes <= 0:
        raise ValueError(f"Byte size must be positive, got {nbytes}.")
    return nbytes


def resolve_npu_or_none(npu: str | None = None) -> str | None:
    """The target NPU: the name pinned on the config, else the attached device's, else None.

    Unlike `_resolve_npu` this does not raise — callers that only pick defaults or bounds must
    keep working on a host with no NPU attached.
    """
    if npu is not None:
        return npu
    return rebel.get_npu_name(0) if rebel.npu_is_available(0) else None


def npu_is_cr13_or_later(npu: str | None = None) -> bool:
    """Whether the NPU is RBLN-CR13 or later — every CR except CR03 (rebel-compiler's `_is_evt1`)."""
    npu = resolve_npu_or_none(npu)
    if not npu:
        return False
    normalized = normalize_npu(npu)
    return normalized.startswith("RBLN-CR") and normalized != "RBLN-CR0"


def normalize_npu(npu: str) -> str:
    """Normalize the NPU string by removing the form factor."""
    match = re.match(r"(RBLN-CA|RBLN-CR)(\d+)", npu)
    if match:
        prefix, num = match.groups()
        if len(num) == 1:
            # Convert "RBLN-CAx" → "RBLN-CA0"
            # (e.g., "RBLN-CA2" -> "RBLN-CA0")
            npu = f"{prefix}0"
        elif len(num) == 2:
            # Strip form factor (e.g., "RBLN-CA15" → "RBLN-CA1")
            npu = f"{prefix}{num[:-1]}"
    return npu


def tp_and_devices_are_ok(
    num_devices: int | None = None,
    device: int | list[int] | None = None,
    npu: str | None = None,
) -> str | None:
    if num_devices is None:
        num_devices = 1

    if device is None:
        device = list(range(num_devices))
    elif isinstance(device, int):
        device = [device]
    elif isinstance(device, list):
        if any(not isinstance(d, int) for d in device):
            return "Device must be a(n) (list of) integer(s)."
        if len(device) != num_devices:
            return f"The number of devices ({len(device)}) does not match `num_devices` ({num_devices})."
    else:
        return f"Invalid device: {device}"

    for device_id in device:
        if device_id < 0:  # if any device is dummy device, skip it
            return None
        if rebel.get_npu_name(device_id) is None:
            return (
                f"Device {device_id} is not a valid NPU device. Please check your NPU status with 'rbln-smi' command."
            )

    if rebel.device_count() < num_devices:
        return f"`num_devices` ({num_devices}) is greater than the number of available devices {rebel.device_count()}."

    if npu is not None:
        for device_id in device:
            npu_name = rebel.get_npu_name(device_id)
            if normalize_npu(npu_name) != normalize_npu(npu):
                return f"Device {device_id} ({npu_name}) is not on the same NPU as {npu}."

    return None


class RBLNPytorchRuntime:
    mandatory_members: ClassVar[list[str]] = []

    def __init__(self, runtime: rebel.Runtime, **kwargs) -> None:
        self.runtime = runtime
        for key, value in kwargs.items():
            setattr(self, key, value)
        for mandatory_member in self.mandatory_members:
            if mandatory_member not in kwargs:
                raise AttributeError(f"`{mandatory_member}` should be assigned to {self.__class__.__name__} objects.")

    def __call__(self, *args: Any, **kwds: Any) -> Any:
        return self.forward(*args, **kwds)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        # filtering useless args or kwarg such as None.
        tensor_args = [arg for arg in args if isinstance(arg, torch.Tensor)]
        tensor_kwargs = {
            key: value for key, value in kwargs.items() if isinstance(value, torch.Tensor) or key == "out"
        }
        return self.runtime(*tensor_args, **tensor_kwargs)

    def __repr__(self) -> str:
        return repr(self.runtime)

    def parameters(self):
        yield torch.tensor([1.0], dtype=torch.float32, device=torch.device("cpu"))


class UnavailableRuntime:
    """
    A placeholder class used when model runtimes are not created.

    This class is returned by RBLNBaseModel._from_compiled_models when rbln_config.create_runtimes=False.
    It provides proper error messages when users attempt to use a model that was loaded without
    runtime creation. A model loaded this way also leaves its compiled models on disk until
    `compiled_models` is accessed.

    Usage:
        1. When compiling models on machines without NPU hardware
        2. When preparing models for later deployment
        3. When only model compilation is needed, not inference
        4. When a node needs only some submodules of a composite model, e.g. a decoder node in a
           disaggregated encoder setup loading the vision encoder with `create_runtimes=False`

    To use a model with runtimes, either:
        - Load the model with from_pretrained(..., rbln_create_runtimes=True)
        - Or set rbln_config={"create_runtimes": True} during loading
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Raises a RuntimeError when the model is called without runtimes."""
        raise self.forward(*args, **kwargs)

    def __len__(self) -> int:
        """Returns 0 since no runtimes are available."""
        return 0

    def __getitem__(self, idx: int) -> Any:
        """Returns self for any index, allowing iteration to work with appropriate errors."""
        return self

    def __iter__(self):
        """Returns an iterator with self as the only item."""
        return iter([self])

    def forward(self, *args: list["torch.Tensor"], **kwargs: "torch.Tensor"):
        """Raises a detailed RuntimeError explaining why inference cannot be performed."""
        raise RuntimeError(
            "Cannot perform inference: RBLN runtime is not available.\n\n"
            "This model was loaded with create_runtimes=False. To use this model for inference:\n"
            "1. Load the model with runtime creation enabled:\n"
            "   model = RBLNModel.from_pretrained(..., rbln_create_runtimes=True)\n"
            "2. Ensure your NPU hardware is properly configured (check with 'rbln-smi' command)\n"
            "3. If you're on a machine without NPU hardware, you need to transfer the model files\n"
            "   to a compatible system with NPU support."
        )

    def __repr__(self) -> str:
        """Returns a detailed string representation of the UnavailableRuntime."""
        return "<UnavailableRuntime: Model loaded without runtime creation (create_runtimes=False)>"


class ContextRblnConfig:
    _local = threading.local()

    def __init__(
        self,
        device=None,
        device_map=None,
        create_runtimes=None,
        activate_profiler=None,
        timeout=None,
    ):
        self.device = device
        self.device_map = device_map
        self.create_runtimes = create_runtimes
        self.activate_profiler = activate_profiler
        self.timeout = timeout
        self._previous_context = None

    def __enter__(self):
        self._previous_context = {
            "device": getattr(self._local, "device", None),
            "device_map": getattr(self._local, "device_map", None),
            "create_runtimes": getattr(self._local, "create_runtimes", None),
            "activate_profiler": getattr(self._local, "activate_profiler", None),
            "timeout": getattr(self._local, "timeout", None),
        }

        if self.device is not None:
            self._local.device = self.device
        if self.device_map is not None:
            self._local.device_map = self.device_map
        if self.create_runtimes is not None:
            self._local.create_runtimes = self.create_runtimes
        if self.activate_profiler is not None:
            self._local.activate_profiler = self.activate_profiler
        if self.timeout is not None:
            self._local.timeout = self.timeout
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._previous_context is not None:
            self._local.device = self._previous_context["device"]
            self._local.device_map = self._previous_context["device_map"]
            self._local.create_runtimes = self._previous_context["create_runtimes"]
            self._local.activate_profiler = self._previous_context["activate_profiler"]
            self._local.timeout = self._previous_context["timeout"]

    @classmethod
    def get_current_context(cls):
        return {
            "device": getattr(cls._local, "device", None),
            "device_map": getattr(cls._local, "device_map", None),
            "create_runtimes": getattr(cls._local, "create_runtimes", None),
            "activate_profiler": getattr(cls._local, "activate_profiler", None),
            "timeout": getattr(cls._local, "timeout", None),
        }
