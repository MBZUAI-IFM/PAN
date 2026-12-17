import sys
import torch
from diffusers.models.modeling_utils import TORCH_INIT_FUNCTIONS
from contextlib import contextmanager


class AllToAllSingle(torch.autograd.Function):
    @staticmethod
    def forward(ctx, group, inp):
        ctx.group = group
        inp = inp.contiguous()
        out = torch.empty_like(inp)
        torch.distributed.all_to_all_single(out, inp, group=group)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        return None, AllToAllSingle.apply(ctx.group, grad_out)


def all_to_all_single(inp, group=None):
    return AllToAllSingle.apply(group, inp)


def _get_attribute(module, path):
    if not path:
        return module
    name, *rest = path
    return _get_attribute(getattr(module, name), rest)


def _save_torch_functions(functions_to_save):
    return {name: _get_attribute(torch, name.split(".")) for name in functions_to_save}


def _restore_torch_functions(saved_functions):
    for name, func in saved_functions.items():
        *path, last = name.split(".")
        module = _get_attribute(torch, path)
        setattr(module, last, func)


_init_empty_weights_keys = [
    "nn.Module.register_parameter",
    "nn.Module.register_buffer",
    "empty",
    "zeros",
    "ones",
    "full",
]


_init_empty_weights_functions = _save_torch_functions(_init_empty_weights_keys)


@contextmanager
def ignore_init_empty_weights(ignore: bool = True):
    if not ignore:
        yield
        return

    old_functions = _save_torch_functions(_init_empty_weights_keys)
    _restore_torch_functions(_init_empty_weights_functions)
    try:
        yield
    finally:
        _restore_torch_functions(old_functions)


_no_init_weights_keys = [f"nn.init.{key}" for key in TORCH_INIT_FUNCTIONS.keys()]
_no_init_weights_functions = _save_torch_functions(_no_init_weights_keys)


@contextmanager
def ignore_no_init_weights(ignore: bool = True):
    if not ignore:
        yield
        return

    old_functions = _save_torch_functions(_no_init_weights_keys)
    _restore_torch_functions(_no_init_weights_functions)
    try:
        yield
    finally:
        _restore_torch_functions(old_functions)


@contextmanager
def filter_stderr_messages(*keywords: list[str], enabled: bool = True):
    if not enabled:
        yield
        return
    _stderr = sys.stderr
    _stderr_write = _stderr.write
    _stderr_has_instance_write = "write" in getattr(_stderr, "__dict__", {}) or "write" in getattr(_stderr, "__slots__", {})
    def _filtered_stderr_write(data):
        if isinstance(data, str) and any(keyword in data for keyword in keywords):
            data = ""
        _stderr_write(data)
    _stderr.write = _filtered_stderr_write
    try:
        yield
    finally:
        if _stderr_has_instance_write:
            _stderr.write = _stderr_write
        else:
            del _stderr.write
