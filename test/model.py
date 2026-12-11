# SPDX-FileCopyrightText: © 2026 GraffiT1
# SPDX-License-Identifier: Apache-2.0
"""Bit-accurate Python reference model of TinyBNN (src/project.v) and of the
two-chip pipeline TinyBNN -> TinyNPU Lite."""

import npu_lite_model as npu

SEVEN_SEG = [0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F]

# Commands (a byte with CMD = 1 and TARGET = 0)
CMD_SHOW_SEG, CMD_IMAGE, CMD_IMAGE_LINK, CMD_SHOW_INDEX = 0x00, 0x01, 0x02, 0x03
LINK_STREAM = 0x41          # the TinyNPU Lite command that TinyBNN sends before its features


def pack(pixels):
    """64 two-bit pixels (0..3, row-major) -> 16 bytes, pixel 4k+p in bits [2p+1:2p] of byte k."""
    return [sum((int(pixels[4 * k + p]) & 3) << (2 * p) for p in range(4)) for k in range(16)]


def unpack(image):
    return [(image[i // 4] >> (2 * (i % 4))) & 3 for i in range(64)]


def infer(net, image):
    """image: 16 bytes. Returns (class, 16 int8 features, 10 scores)."""
    x = unpack(image)
    feats, hidden = [], []
    for w, t in zip(net["w1"], net["t"]):
        m = sum(xi if wi else 3 - xi for xi, wi in zip(x, w))
        g = m - t
        feats.append(max(-128, min(127, g)))
        hidden.append(g > 0)
    scores = [c + sum(wk for wk, h in zip(w, hidden) if h) for w, c in zip(net["w2"], net["c"])]
    best = 0
    for k in range(10):
        if scores[k] > scores[best]:
            best = k
    return best, feats, scores


def link_ops(head):
    """TinyNPU Lite ops that compute the 10 outputs from the 16 features that TinyBNN
    has just streamed into the destination buffer."""
    ops = [("swap",), ("clear", 2), ("set_mask", 1)]
    for r in range(10):
        ops += [("load_bias", head["bias"][r]), ("set_scale", 0, head["shift"], head["scale"][r]),
                ("load_w", head["weight"][r]), ("run", 1)]
    return ops


def link_infer(head, feats):
    """The TinyNPU Lite side on its model: returns (class, logits, bytes forwarded)."""
    chip = npu.TinyNPULite()
    chip.apply(("stream", feats, 1))
    logits, nbytes = [], 0
    for op in link_ops(head):
        chip.apply(op)
        nbytes += len(npu.encode(op))
        if op[0] == "run":
            logits.append(chip.res)
    return chip.am_idx, logits, nbytes
