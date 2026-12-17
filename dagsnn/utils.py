"""Small helpers shared by the other modules: seeding, device selection, logging, JSON output."""
import json
import logging
import os
import random
import sys
import time

import numpy as np
import torch

IS_WINDOWS = sys.platform.startswith("win")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(spec):
    """Turn the ``--device`` argument (auto | cpu | cuda | cuda:0) into a torch.device."""
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "--device %s was asked for, but this torch build cannot use CUDA (torch.cuda.is_available() is False). "
            "Use --device auto / cpu, or install a CUDA build of torch." % spec)
    return torch.device(spec)


def pick_lif_backend(device, requested="auto"):
    """Backend of the spikingjelly LIF neurons.

    'torch' works everywhere.  'cupy' is faster but needs a CUDA device, the cupy package
    and a working CUDA compiler, so 'auto' only picks it after a real forward *and*
    backward pass succeeded on an input shaped like the ones of the backbone.
    """
    if requested != "auto":
        return requested
    if device.type != "cuda":
        return "torch"
    try:
        from spikingjelly.activation_based import functional, neuron
        probe = neuron.LIFNode(step_mode="m", backend="cupy", v_reset=0.0, detach_reset=True).to(device)
        probe.train()
        x = torch.rand(4, 4, 16, 8, 8, device=device, requires_grad=True)   # [T, B, C, H, W]
        probe(x).sum().backward()                 # compiles the forward and the backward kernel
        functional.reset_net(probe)
        if not bool(torch.isfinite(x.grad).all()):
            raise RuntimeError("the cupy backend produced a non-finite gradient")
        return "cupy"
    except Exception:  # cupy missing, compiler missing, kernel failed: fall back silently
        return "torch"


def setup_logger(log_path=None):
    logger = logging.getLogger("dagsnn")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    if log_path:
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def to_jsonable(obj):
    """Recursively turn numpy / torch objects into plain Python so the result can be saved as JSON."""
    if isinstance(obj, dict):
        return {str(key): to_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(value) for value in obj]
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, torch.device):
        return str(obj)
    return obj


def save_json(obj, path):
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(to_jsonable(obj), handle, indent=1, ensure_ascii=False)
    os.replace(tmp_path, path)


def fmt_duration(seconds):
    seconds = int(round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return "%dh%02dm%02ds" % (hours, minutes, secs)
    if minutes:
        return "%dm%02ds" % (minutes, secs)
    return "%ds" % secs


class Timer(object):
    def __init__(self):
        self.total = 0.0
        self._start = None

    def start(self):
        self._start = time.time()

    def stop(self):
        self.total += time.time() - self._start
        self._start = None
        return self.total
