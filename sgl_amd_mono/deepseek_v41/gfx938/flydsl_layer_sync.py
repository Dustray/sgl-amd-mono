# SPDX-License-Identifier: Apache-2.0
"""Device-scope hand-offs for a fixed-size, ordered layer launch."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, rocdl
from flydsl.expr import buffer_ops as bo
from flydsl.expr.typing import T, as_ir_value

K1_FAILURE = 3
ROUTED_FFN_FAILURE = 4
ATTENTION_BACK_FAILURE = 5


def _global_word(ptr):
    addr = fx.ptrtoint(ptr)
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(addr)).result


def _load_flag(ptr):
    return fx.Int32(llvm.LoadOp(
        T.i32, ptr, alignment=4, ordering=llvm.AtomicOrdering.acquire, syncscope="agent",
    ).result)


def _clock():
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


@flyc.jit
def phase_barrier(state, status, phase, blocks, deadline, peer_failure, failure_code, phases=3):
    """Publish device writes and wait for this phase's arrivals.

    Power-of-two grids use the high ticket bits as the epoch. The 320-CTA
    grid advances a separate epoch so ticket wraparound needs no host reset.
    All blocks still arrive on failure, and the next EP exchange sees it.
    """
    ptr = fx.get_iter(state)
    counter = _global_word(ptr + phase)
    error = _global_word(ptr + (2 * phases if blocks == 320 else phases))
    tid = fx.thread_idx.x
    llvm.FenceOp(llvm.AtomicOrdering.release, syncscope="agent")
    gpu.barrier()
    if tid == 0:
        if const_expr(blocks == 320):
            published = _global_word(ptr + phases + phase)
            expected = _load_flag(published) + 1
        else:
            published = counter
        ticket = fx.Int32(llvm.AtomicRMWOp(
            llvm.AtomicBinOp.add, counter, as_ir_value(fx.Int32(1)),
            llvm.AtomicOrdering.acq_rel, syncscope="agent", alignment=4,
        ).result)
        if const_expr(blocks == 320):
            if ticket == blocks - 1:
                llvm.StoreOp(
                    as_ir_value(fx.Int32(0)), counter, alignment=4,
                    ordering=llvm.AtomicOrdering.release, syncscope="agent",
                )
                llvm.StoreOp(
                    as_ir_value(expected), published, alignment=4,
                    ordering=llvm.AtomicOrdering.release, syncscope="agent",
                )
        else:
            expected = (ticket | (blocks - 1)) + 1
        seen = _load_flag(published)
        failed = _load_flag(error) != 0
        if (seen != expected) & ~failed:
            start = _clock()
            polls = fx.Int32(0)
            while (seen != expected) & ~failed:
                rocdl.s_sleep(1)
                seen = _load_flag(published)
                failed = _load_flag(error) != 0
                polls = polls + 1
                if (polls & 63) == 0:
                    failed = failed | (_clock() - start > deadline)
        if failed:
            llvm.AtomicRMWOp(
                llvm.AtomicBinOp._or, error, as_ir_value(fx.Int32(1 << phase)),
                llvm.AtomicOrdering.release, syncscope="agent", alignment=4,
            )
            # The first EP header word is observed by every rank's exchange.
            flag = bo.create_buffer_resource(peer_failure, num_records_bytes=4)
            bo.buffer_store(fx.Int32(failure_code), flag, 0, cache_modifier=3)
            rocdl.s_waitcnt(0)
        fx.ptr_store(fx.Int32(failed), status)
    gpu.barrier()
    llvm.FenceOp(llvm.AtomicOrdering.acquire, syncscope="agent")
    return fx.ptr_load(status) == 0
