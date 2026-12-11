# SPDX-FileCopyrightText: © 2026 GraffiT1
# SPDX-License-Identifier: Apache-2.0
"""Train TinyBNN on the scikit-learn 8x8 digits and write its hard-wired constants.

- hidden layer: 16 neurons with binary (+1/-1) weights over 64 two-bit pixels
- output layer: int4 weights over the 16 hidden bits (used when the chip works alone)
- link head: a 16-input int4 layer for TinyNPU Lite, trained on the 16 features that
  TinyBNN streams out (used when the two chips work together)

Writes test/bnn.json and the constants between the GENERATED markers in src/project.v.

    pip install scikit-learn numpy
    python tools/train_bnn.py
"""
import json
import os
import re
import sys

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "test"))
import model  # noqa: E402

H = 16
digits = load_digits()
Xtr, Xte, ytr, yte = train_test_split(digits.data, digits.target, test_size=0.25, random_state=0)


def enc(X):
    """8x8 image with 0..16 grey levels -> 64 two-bit pixels (0..3)."""
    return np.clip(np.floor(X / 4), 0, 3).astype(int)


def fq(w, lim=7):
    s = np.abs(w).max() / lim + 1e-12
    return np.clip(np.round(w / s), -lim - 1, lim) * s, s


def train(seed, epochs=300):
    rng = np.random.default_rng(seed)
    A = enc(Xtr) * 2.0 - 3
    W1 = rng.normal(0, .5, (H, 64)); b1 = np.zeros(H)
    W2 = rng.normal(0, .3, (10, H)); b2 = np.zeros(10)
    P = [W1, b1, W2, b2]
    M = [np.zeros_like(p) for p in P]; V = [np.zeros_like(p) for p in P]
    oh = np.eye(10)[ytr]; step = 0
    for ep in range(epochs):
        lr = 0.01 * (0.5 if ep > epochs * .6 else 1) * (0.2 if ep > epochs * .85 else 1)
        order = rng.permutation(len(A))
        for i in range(0, len(order), 64):
            ix = order[i:i + 64]; x = A[ix]
            s1 = np.sign(W1) + (W1 == 0); z1 = x @ s1.T + b1
            h = (z1 > 0).astype(float)
            q2, _ = fq(W2); z2 = h @ q2.T + b2
            p = np.exp(z2 - z2.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            dz2 = (p - oh[ix]) / len(ix)
            dz1 = (dz2 @ q2) * (np.abs(z1) < 36) / 6          # straight-through estimator
            G = [dz1.T @ x, dz1.sum(0), dz2.T @ h, dz2.sum(0)]
            step += 1
            for k, (pp, g) in enumerate(zip(P, G)):           # Adam
                M[k] = .9 * M[k] + .1 * g; V[k] = .999 * V[k] + .001 * g * g
                pp -= lr * (M[k] / (1 - .9 ** step)) / (np.sqrt(V[k] / (1 - .999 ** step)) + 1e-8)
            np.clip(W1, -1, 1, out=W1)
    w1 = (W1 >= 0).astype(int)
    # z = sum s*(2x-3) + b = 2m - 192 + b with m = sum(w ? x : 3-x);  z > 0  <=>  m > T
    T = np.clip(np.floor((192 - b1) / 2), 0, 191).astype(int)
    q, s = fq(W2)
    return {"w1": w1.tolist(), "t": T.tolist(), "w2": np.round(q / s).astype(int).tolist(),
            "c": np.clip(np.round(b2 / s), -32, 31).astype(int).tolist()}


def accuracy(net, X, y):
    return float(np.mean([model.infer(net, model.pack(enc(x)))[0] == t for x, t in zip(X, y)]))


# --- pick the network by training accuracy only ---
best = None
for seed in range(8):
    net = train(seed)
    acc = accuracy(net, Xtr, ytr)
    print(f"seed {seed}: train {acc:.4f}")
    if best is None or acc > best[0]:
        best = (acc, seed, net)
train_acc, seed, net = best
alone = accuracy(net, Xte, yte)

# --- link head for TinyNPU Lite: int4 weights over the 16 streamed features ---
Ftr = np.array([model.infer(net, model.pack(enc(x)))[1] for x in Xtr], dtype=float)
Fte = np.array([model.infer(net, model.pack(enc(x)))[1] for x in Xte], dtype=float)
SF = 1 / 32.0
rng = np.random.default_rng(7)
W = rng.normal(0, .1, (10, H)); b = np.zeros(10)
P = [W, b]; M = [np.zeros_like(p) for p in P]; V = [np.zeros_like(p) for p in P]
oh = np.eye(10)[ytr]; step = 0


def fq_rows(w):
    s = np.abs(w).max(axis=1, keepdims=True) / 7.0 + 1e-12
    q = np.clip(np.round(w / s), -8, 7)
    return q * s, q.astype(int), s[:, 0]


for ep in range(400):
    order = rng.permutation(len(Ftr))
    for i in range(0, len(order), 64):
        ix = order[i:i + 64]; x = Ftr[ix] * SF
        q = fq_rows(W)[0]; z = x @ q.T + b
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        dz = (p - oh[ix]) / len(ix)
        G = [dz.T @ x, dz.sum(0)]
        step += 1
        for k, (pp, g) in enumerate(zip(P, G)):
            M[k] = .9 * M[k] + .1 * g; V[k] = .999 * V[k] + .001 * g * g
            pp -= 0.01 * (M[k] / (1 - .9 ** step)) / (np.sqrt(V[k] / (1 - .999 ** step)) + 1e-8)
_, Wq, s = fq_rows(W)
z = (Ftr * SF) @ (Wq * s[:, None]).T + b
SO = np.abs(z).max() / 127.0
ratio = s * SF / SO
shift = 15
while shift > 0 and max(round(r * 2 ** shift) for r in ratio) > 255:
    shift -= 1
head = {"weight": Wq.tolist(), "bias": np.clip(np.round(b / (s * SF)), -32768, 32767).astype(int).tolist(),
        "scale": [int(min(255, round(r * 2 ** shift))) for r in ratio], "shift": shift}
linked = float(np.mean([model.link_infer(head, f.astype(int).tolist())[0] == t for f, t in zip(Fte, yte)]))
print(f"seed {seed}: TinyBNN alone {alone:.4f}, with TinyNPU Lite {linked:.4f} on {len(yte)} test images")

out = {"net": net, "head": head, "seed": seed, "train_accuracy": train_acc,
       "test_accuracy_alone": alone, "test_accuracy_linked": linked, "test_images": len(yte),
       "labels": yte.tolist(), "images": [bytes(model.pack(enc(x))).hex() for x in Xte]}
with open(os.path.join(ROOT, "test", "bnn.json"), "w") as f:
    json.dump(out, f, separators=(",", ":"))

# --- write the constants into the Verilog ---
def bits(values, width):
    """values[0] ends up in the lowest bits."""
    word = 0
    for i, v in enumerate(values):
        word |= (v & ((1 << width) - 1)) << (i * width)
    return f"{len(values) * width}'h{word:0{(len(values) * width + 3) // 4}X}"


gen = "\n".join([
    f"  localparam [1023:0] W1 = {bits([b for row in net['w1'] for b in row], 1)};",
    f"  localparam [127:0]  TH = {bits(net['t'], 8)};",
    f"  localparam [639:0]  W2 = {bits([w for row in net['w2'] for w in row], 4)};",
    f"  localparam [59:0]   CB = {bits(net['c'], 6)};",
])
path = os.path.join(ROOT, "src", "project.v")
src = open(path).read()
src = re.sub(r"(// GENERATED BEGIN[^\n]*\n).*?(  // GENERATED END)", lambda m: m.group(1) + gen + "\n" + m.group(2), src, flags=re.S)
open(path, "w").write(src)
