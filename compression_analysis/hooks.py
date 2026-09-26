"""Safe streaming PyTorch activation hooks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

from .layer_metadata import LayerMetadata, classify_module, should_hook_module


@dataclass(frozen=True)
class CapturedTensor:
    sample_index: int
    metadata: LayerMetadata
    module_order: int
    invocation_index: int
    tensor_role: str
    tensor_index: str
    tensor: object


def extract_tensors(value, prefix: str = "0") -> Iterator[tuple[str, object]]:
    """Recursively yield unique tensors from nested module values."""
    import torch

    seen: set[int] = set()

    def walk(item, path: str):
        if torch.is_tensor(item):
            identity = id(item)
            if identity not in seen:
                seen.add(identity)
                yield path, item
            return
        if isinstance(item, (tuple, list)):
            for index, child in enumerate(item):
                child_path = str(index) if path == "" else f"{path}.{index}"
                yield from walk(child, child_path)
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                child_path = str(key) if path == "" else f"{path}.{key}"
                yield from walk(item[key], child_path)

    yield from walk(value, "" if isinstance(value, (tuple, list, dict)) else prefix)


class ActivationHookManager:
    """Register selected hooks and synchronously stream CPU tensors to a callback."""

    def __init__(self, model, callback: Callable[[CapturedTensor], None]) -> None:
        self.model = model
        self.callback = callback
        self.handles: list[object] = []
        self.sample_index = -1
        self.registered_modules: list[str] = []
        self._invocation_counts: dict[tuple[int, int], int] = {}
        self._active_invocations: dict[tuple[int, int], int] = {}

    @property
    def active_handle_count(self) -> int:
        return len(self.handles)

    def register(self) -> "ActivationHookManager":
        if self.handles:
            raise RuntimeError("Hooks are already registered")
        order = 0
        for name, module in self.model.named_modules():
            if not name or not should_hook_module(module):
                continue
            metadata = classify_module(name, module)

            def emit(value, role, invocation_index, *, metadata=metadata, module_order=order):
                for tensor_index, tensor in extract_tensors(value):
                    cpu_tensor = tensor.detach().to(device="cpu").contiguous().clone()
                    self.callback(CapturedTensor(
                        self.sample_index, metadata, module_order, invocation_index, role,
                        tensor_index or "0", cpu_tensor,
                    ))

            def pre_hook(_module, inputs, *, emit=emit, module_order=order):
                key = (self.sample_index, module_order)
                invocation_index = self._invocation_counts.get(key, 0)
                self._invocation_counts[key] = invocation_index + 1
                self._active_invocations[key] = invocation_index
                emit(inputs, "input", invocation_index)

            def post_hook(_module, _inputs, output, *, emit=emit, module_order=order):
                key = (self.sample_index, module_order)
                invocation_index = self._active_invocations.pop(key)
                emit(output, "output", invocation_index)

            # A pre-hook is required for true pre-activation values when the
            # module performs an in-place nonlinearity such as ReLU(inplace=True).
            self.handles.append(module.register_forward_pre_hook(pre_hook))
            self.handles.append(module.register_forward_hook(post_hook))
            self.registered_modules.append(name)
            order += 1
        return self

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self._active_invocations.clear()

    def __enter__(self) -> "ActivationHookManager":
        return self.register()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.remove()
