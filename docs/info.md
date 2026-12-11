<!---

This file is used to generate your project datasheet. Please fill in the information below and delete any unused
sections.

You can also include images in this folder and reference them in the markdown. Each image must be less than
512 kb in size, and the combined size of all images must be less than 1 MB.
-->

## How it works

TinyBNN is a small neural network whose weights are **constants in the logic**: there is no
weight memory and nothing to load. It recognises handwritten digits on its own, and it is the
front end of the companion project **TinyNPU Lite**.

- **Input.** An 8x8 image with 2 bits per pixel, sent as 16 bytes (4 pixels per byte).
- **Hidden layer.** 16 neurons with binary (+1 / -1) weights over the 64 pixels. One pixel is
  processed per clock: a neuron adds `x` or `3 - x` for each pixel, depending on its weight bit,
  and compares the sum with its threshold. The 1024 weight bits are a logic ROM.
- **Output layer.** 10 outputs with int4 weights over the 16 hidden bits, a bias each, and an
  argmax. The digit is shown on the 7-segment display.
- An image takes 1184 clocks (1024 for the hidden layer, 160 for the output layer). The chip is
  signed off at 10 MHz, so that is about 0.12 ms.

The network is trained with `tools/train_bnn.py` (straight-through estimator, plain NumPy) on the
scikit-learn 8x8 digits. On the 450 held-out test images it recognises
**90.0 %** on its own.

### Working with TinyNPU Lite

All projects of a Tiny Tapeout chip share the pins, so two projects cannot run on one chip at
the same time. With two demo boards (two copies of the chip) TinyBNN is selected on one and
TinyNPU Lite on the other, and three groups of pins are wired from the TinyBNN board to the
TinyNPU Lite board:

| TinyBNN | TinyNPU Lite |
|---------|--------------|
| `uo_out[7:0]` | `ui_in[7:0]` |
| `uio[0]` LINK_STROBE | `uio[0]` STROBE |
| `uio[1]` LINK_CMD | `uio[1]` CMD |
| `uio[7]` LINK_BUSY (input) | `uio[4]` BUSY |

(plus ground; the RP2040 of the TinyNPU Lite board must leave its `ui_in`, `uio[0]` and `uio[1]`
undriven.)

- **Feature stream.** In link mode TinyBNN sends the TinyNPU Lite command `STREAM` (`0x41`) and
  then its 16 hidden features (int8, sum minus threshold), one every 64 clocks. They land in
  TinyNPU Lite's activation buffer without passing through the host.
- **Bridge.** A host byte with `TARGET` = 1 is forwarded unchanged to TinyNPU Lite, so the host
  of the TinyBNN board loads the weights of the output layer and starts the 10 neurons
  (`LOAD_BIAS`, `SET_SCALE`, `LOAD_W`, `RUN` for each).
- **One BUSY.** While the link is in use, TinyBNN's `BUSY` also covers a byte on its way and
  TinyNPU Lite's own `BUSY`, so the host follows one handshake for both chips. TinyNPU Lite's
  clock must be at least half as fast as TinyBNN's.
- TinyNPU Lite then shows the digit on the 7-segment display of its own board.

What this changes for TinyNPU Lite: on its own it needs about 5400 host bytes per image for the
64-32-10 network, because the host streams the image once per neuron. With TinyBNN in front the
host sends the image once (17 bytes) and about 240 bytes for the output layer. The two chips
together recognise **95.6 %** of the 450 test images, against
90.0 % for TinyBNN alone: the hard-wired layer supplies the features
and the programmable int4 layer on TinyNPU Lite makes better use of them than the hard-wired
output layer can. The output layer on TinyNPU Lite can be retrained without a new chip.

### Host interface

The host puts a byte on `ui_in`, sets `CMD` (`uio[3]`) and `TARGET` (`uio[4]`), and then
**toggles `STROBE` (`uio[2]`)**. Data must be stable before the toggle and the toggles must be at
least 4 clocks apart. Bytes are ignored while `BUSY` (`uio[5]`) is high. `LINK_BUSY` (`uio[7]`)
is only looked at while `uo_out` is the link data bus, so it may be left open when TinyBNN works
alone; command `0x00` returns to that state.

| Byte | CMD | TARGET | Effect |
|------|-----|--------|--------|
| `0x00` | 1 | 0 | `uo_out` shows the digit on the 7-segment display (default) |
| `0x01` | 1 | 0 | An image follows: 16 data bytes, then the network runs |
| `0x02` | 1 | 0 | As `0x01`, and the features are streamed to TinyNPU Lite; `uo_out` becomes the link data bus |
| `0x03` | 1 | 0 | `uo_out` shows `{done, 3'b000, digit}` |
| pixels | 0 | 0 | Image byte *k*: pixel *4k+p* in bits `[2p+1:2p]`, row by row |
| any | any | 1 | Forwarded to TinyNPU Lite with the same `CMD` flag; `uo_out` becomes the link data bus |

`DONE` (`uio[6]`) is high when a result is valid.

## How to test

Reset the chip: the 7-segment display shows `-`. Send `0x01` as a command and then the 16 image
bytes: about 1200 clocks later `DONE` goes high and the display shows the digit.
`tools/tinybnn_host.py` is a small MicroPython driver for the RP2040 of the demo board, and
`test/bnn.json` contains the 450 test images in this format with their labels.

The cocotb testbench checks the RTL (and the gate-level netlist) against the bit-accurate model
in `test/model.py`: all 450 test images on TinyBNN alone, and the two-chip pipeline with the RTL
of TinyNPU Lite wired to the link outputs.

## External hardware

None for TinyBNN alone. For the two-chip pipeline: a second Tiny Tapeout demo board with
TinyNPU Lite selected, and 12 jumper wires.
