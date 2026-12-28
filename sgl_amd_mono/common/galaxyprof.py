# SPDX-License-Identifier: Apache-2.0
"""Shared HIP header and DLPack bridge for galaxyprof-enabled model runners."""

import ctypes as ct
from functools import cache
import os
from pathlib import Path

import torch


def device_source():
    source = Path(__file__).resolve().parents[2] / "galaxyprof/include/galaxyprof/device.h"
    return {"galaxyprof/device.h": source.read_text()}


def prefix():
    path = os.environ.get("GALAXYPROF_PREFIX")
    return Path(path).resolve() if path else Path(__file__).resolve().parents[2] / "build/galaxyprof-install"


@cache
def library(model):
    lib = ct.CDLL(str(prefix() / "lib" / f"libgalaxyprof_{model}.so"))
    handle, integer, string = ct.c_void_p, ct.c_int, ct.c_char_p
    ints, out = ct.POINTER(integer), ct.POINTER(handle)
    lib.gp_error.restype = string
    lib.gp_start.argtypes = [out, string, integer, integer, integer, integer, integer, ints, integer]
    lib.gp_close.argtypes = [handle]
    lib.gp_close.restype = None
    lib.gp_forward.argtypes = [handle, string, string, integer]
    lib.gp_begin.argtypes = [handle, ints, integer, ints]
    lib.gp_frame.argtypes = [out, integer, integer]
    lib.gp_release.argtypes = [handle]
    lib.gp_release.restype = None
    lib.gp_view.argtypes = [handle, string, integer, integer, out]
    lib.gp_snapshot.argtypes = [handle, handle, ct.c_uint64]
    lib.gp_finish.argtypes = [handle, string]
    lib.gp_requests.argtypes = [string, string, ints, ct.POINTER(ct.c_int64), integer]
    return lib


def check(lib, status):
    if status:
        raise RuntimeError(lib.gp_error().decode())


def save_requests(model, path, session, requests):
    lib = library(model)
    ranks = (ct.c_int * len(requests))(*(r["dp_rank"] for r in requests))
    windows = []
    for request in requests:
        start = request["start_monotonic_ns"]
        windows.extend((start, start + round(request["e2e_s"] * 1e9)))
    bounds = (ct.c_int64 * len(windows))(*windows)
    check(lib, lib.gp_requests(os.fsencode(path), session.encode(), ranks, bounds, len(requests)))


class Frame:
    def __init__(self, lib, rows, peer):
        self.lib = lib
        self.handle = ct.c_void_p()
        check(lib, lib.gp_frame(ct.byref(self.handle), rows, peer))

    def __del__(self):
        if self.handle:
            self.lib.gp_release(self.handle)

    def timeline(self, kind, layer, x):
        tensor = ct.c_void_p()
        check(self.lib, self.lib.gp_view(self.handle, kind.encode(), layer, x.shape[0], ct.byref(tensor)))
        capsule = ct.pythonapi.PyCapsule_New
        capsule.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_void_p]
        capsule.restype = ct.py_object
        return torch.utils.dlpack.from_dlpack(capsule(tensor, b"dltensor", None))


class Session:
    def __init__(self, model, plan, rank, graph):
        self.lib = library(model)
        self.handle = ct.c_void_p()
        owners = plan["request_ranks"]
        ranks = (ct.c_int * len(owners))(*owners)
        check(self.lib, self.lib.gp_start(
            ct.byref(self.handle), plan["id"].encode(), rank, graph, plan["mtp"],
            plan["steps"], plan.get("skip", 0), ranks, len(owners),
        ))

    def __del__(self):
        if self.handle:
            self.lib.gp_close(self.handle)

    def begin(self, rows):
        step = ct.c_int()
        counts = (ct.c_int * len(rows))(*rows) if rows is not None else None
        check(self.lib, self.lib.gp_begin(self.handle, counts, len(counts) if counts is not None else 0,
                                         ct.byref(step)))
        return step.value

    def forward(self, model, mode, rows, call, *args, **kwargs):
        check(self.lib, self.lib.gp_forward(self.handle, model.encode(), mode.encode(), rows))
        try:
            return call(*args, **kwargs)
        finally:
            check(self.lib, self.lib.gp_forward(self.handle, None, None, 0))

    def snapshot(self, frame):
        stream = torch.cuda.current_stream().cuda_stream
        check(self.lib, self.lib.gp_snapshot(self.handle, frame.handle, stream))

    def finish(self, path):
        check(self.lib, self.lib.gp_finish(self.handle, os.fsencode(path)))
