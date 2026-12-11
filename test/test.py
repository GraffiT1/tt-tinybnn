# SPDX-FileCopyrightText: © 2026 GraffiT1
# SPDX-License-Identifier: Apache-2.0
"""cocotb tests for TinyBNN, checked against the bit-accurate model in model.py.

The testbench also contains TinyNPU Lite, wired to TinyBNN's link outputs as it
would be between two demo boards, so the two-chip pipeline is simulated as well.

Gate-level simulation (make GATES=yes, run by the gds GitHub action) runs the
same tests on fewer images.
"""

import json
import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge

import model
import npu_lite_model as npu

GATE_LEVEL = os.environ.get("GATES") == "yes"
CLK_NS = 50  # 20 MHz

with open(os.path.join(os.path.dirname(__file__), "bnn.json")) as _f:
    DATA = json.load(_f)
IMAGES = [list(bytes.fromhex(h)) for h in DATA["images"]]


class Host:
    """Drives TinyBNN: data on ui_in, uio[3] = command, uio[4] = target, toggle uio[2]."""

    def __init__(self, dut):
        self.dut = dut
        self.strobe = 0

    async def reset(self):
        dut = self.dut
        cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
        dut.ena.value = 1
        dut.ui_in.value = 0
        dut.uio_in.value = 0
        self.strobe = 0
        dut.rst_n.value = 0
        await ClockCycles(dut.clk, 10)
        await FallingEdge(dut.clk)
        dut.rst_n.value = 1
        await ClockCycles(dut.clk, 8)
        await FallingEdge(dut.clk)

    def busy(self):
        return (int(self.dut.uio_out.value) >> 5) & 1

    def done(self):
        return (int(self.dut.uio_out.value) >> 6) & 1

    def npu_busy(self):
        return (int(self.dut.npu_uio_out.value) >> 4) & 1

    async def byte(self, value, cmd=0, target=0):
        self.strobe ^= 1
        self.dut.ui_in.value = value
        self.dut.uio_in.value = (target << 4) | (cmd << 3) | (self.strobe << 2)
        for _ in range(4):
            await FallingEdge(self.dut.clk)

    async def wait_idle(self, limit=5000):
        for _ in range(limit):
            if not self.busy():
                return
            await FallingEdge(self.dut.clk)
        raise AssertionError("TinyBNN stayed busy")

    async def image(self, image, link=False):
        await self.byte(model.CMD_IMAGE_LINK if link else model.CMD_IMAGE, cmd=1)
        for b in image:
            await self.byte(b)
        await self.wait_idle()
        await FallingEdge(self.dut.clk)              # the output register follows one clock later

    async def show(self, what):
        await self.byte(what, cmd=1)
        await FallingEdge(self.dut.clk)
        return int(self.dut.uo_out.value)

    # -- bytes for TinyNPU Lite, forwarded by TinyBNN -------------------
    async def npu_op(self, op):
        for value, cmd in npu.encode(op):
            await self.byte(value, cmd=cmd, target=1)
            for _ in range(6):                       # link strobe and TinyNPU Lite synchroniser
                await FallingEdge(self.dut.clk)
            for _ in range(2000):
                if not self.npu_busy():
                    break
                await FallingEdge(self.dut.clk)

    async def npu_read(self, index):
        await self.npu_op(("read", index))
        await FallingEdge(self.dut.clk)
        return int(self.dut.npu_uo_out.value)


npu_encode = npu.encode
npu.encode = lambda op: [(0xA0 | op[1], 1)] if op[0] == "read" else npu_encode(op)


@cocotb.test()
async def test_reset(dut):
    """After reset the chip is idle and shows '-' on the 7-segment output."""
    host = Host(dut)
    await host.reset()
    assert int(dut.uio_oe.value) == 0xE3
    assert not host.busy() and not host.done()
    assert int(dut.uo_out.value) == 0x40, "7-segment output must show '-' before any inference"


@cocotb.test()
async def test_standalone(dut):
    """TinyBNN alone: every test image gives the model's digit; the accuracy is the trained one."""
    host = Host(dut)
    await host.reset()
    count = 4 if GATE_LEVEL else len(IMAGES)
    correct = 0
    for n in range(count):
        want, _, _ = model.infer(DATA["net"], IMAGES[n])
        await host.image(IMAGES[n])
        assert host.done()
        assert int(dut.uo_out.value) == model.SEVEN_SEG[want], f"image {n}: 7-segment"
        correct += want == DATA["labels"][n]
        if n % 16 == 0:
            assert await host.show(model.CMD_SHOW_INDEX) == 0x80 | want, f"image {n}: index"
            assert await host.show(model.CMD_SHOW_SEG) == model.SEVEN_SEG[want]
    dut._log.info(f"TinyBNN alone: {correct}/{count} digits recognised")
    if not GATE_LEVEL:
        assert abs(correct / count - DATA["test_accuracy_alone"]) < 1e-9


@cocotb.test()
async def test_link(dut):
    """TinyBNN streams its features into TinyNPU Lite, which computes the output layer;
    the host talks to TinyNPU Lite only through TinyBNN."""
    host = Host(dut)
    await host.reset()
    assert await host.npu_read(npu.RD_ID) == npu.CHIP_ID, "TinyNPU Lite answers through the bridge"
    await host.npu_op(("config", 0))
    count = 2 if GATE_LEVEL else 60
    correct = 0
    for n in range(count):
        _, feats, _ = model.infer(DATA["net"], IMAGES[n])
        want, want_logits, _ = model.link_infer(DATA["head"], feats)
        await host.image(IMAGES[n], link=True)          # features go to TinyNPU Lite
        await ClockCycles(dut.clk, 8)
        logits = []
        for op in model.link_ops(DATA["head"]):
            await host.npu_op(op)
            if op[0] == "run":
                logits.append(npu.sext(await host.npu_read(npu.RD_RES), 8))
        assert logits == want_logits, f"image {n}: logits {logits}, model {want_logits}"
        assert await host.npu_read(npu.RD_ARGMAX) == want
        assert await host.npu_read(npu.RD_SEG) == npu.SEVEN_SEG[want], "digit on TinyNPU Lite's display"
        correct += want == DATA["labels"][n]
    dut._log.info(f"TinyBNN + TinyNPU Lite: {correct}/{count} digits recognised")


@cocotb.test()
async def test_bridge_idle(dut):
    """Bytes for TinyBNN do not reach TinyNPU Lite, and a standalone image leaves the link quiet."""
    host = Host(dut)
    await host.reset()
    before = int(dut.uio_out.value) & 3
    await host.image(IMAGES[0])
    await host.show(model.CMD_SHOW_INDEX)
    assert int(dut.uio_out.value) & 3 == before, "link strobe and command flag must not move"
    assert int(dut.npu_uo_out.value) == 0x40, "TinyNPU Lite is untouched"
