# SPDX-FileCopyrightText: © 2026 GraffiT1
# SPDX-License-Identifier: Apache-2.0
"""MicroPython host driver for TinyBNN on the Tiny Tapeout demo board (RP2040).

Copy this file and test/model.py (with npu_lite_model.py) to the board. Not yet tried on
hardware (the chip does not exist yet): the pin access goes through the small functions at
the top, which use the Tiny Tapeout MicroPython SDK names.

    from tinybnn_host import TinyBNNHost
    bnn = TinyBNNHost()
    print(bnn.digit(image))            # image: 16 bytes, see model.pack()
    bnn.digit(image, link=True)        # also stream the features to TinyNPU Lite
    bnn.npu_ops(model.link_ops(head))  # output layer on TinyNPU Lite, through the bridge
"""
from ttboard.demoboard import DemoBoard

import model
import npu_lite_model as npu

tt = DemoBoard.get()


def _set_inputs(data, cmd, target, strobe):
    tt.ui_in.value = data
    tt.uio_in.value = (target << 4) | (cmd << 3) | (strobe << 2)


def _busy():
    return (int(tt.uio_out.value) >> 5) & 1


class TinyBNNHost:
    def __init__(self, project="tt_um_graffit1_tinybnn", clock_hz=20_000_000):
        getattr(tt.shuttle, project).enable()
        tt.uio_oe_pico.value = 0b0001_1100   # the RP2040 drives STROBE, CMD and TARGET only
                                             # (leave uio[7] to TinyNPU Lite's BUSY, or tie it low)
        tt.clock_project_PWM(clock_hz)
        tt.reset_project(True)
        self.strobe = 0
        _set_inputs(0, 0, 0, 0)
        tt.reset_project(False)

    def byte(self, value, cmd=0, target=0):
        _set_inputs(value, cmd, target, self.strobe)   # data first ...
        self.strobe ^= 1
        _set_inputs(value, cmd, target, self.strobe)   # ... then the toggle
        while _busy():
            pass

    def digit(self, image, link=False):
        self.byte(model.CMD_IMAGE_LINK if link else model.CMD_IMAGE, cmd=1)
        for b in image:
            self.byte(b)
        if link:
            return None
        self.byte(model.CMD_SHOW_INDEX, cmd=1)
        value = int(tt.uo_out.value) & 15
        self.byte(model.CMD_SHOW_SEG, cmd=1)
        return value

    def npu_ops(self, ops):
        """Send TinyNPU Lite ops through the bridge. With TinyNPU Lite's BUSY wired to
        LINK_BUSY (uio[7]), byte() waits for TinyNPU Lite as well."""
        for op in ops:
            for value, cmd in npu.encode(op):
                self.byte(value, cmd=cmd, target=1)
