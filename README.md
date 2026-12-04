# vajra-detml  (v2.0)

**Bit-reproducible, pure-integer neural-network training** — the *same* trained
model (byte-identical weights) on **x86_64, ARM64, RISC-V 64, and big-endian s390x**.
Zero floating-point, zero `libm`. Two models on real MNIST: an **MLP** and a **CNN**.

Most ML is **not reproducible across hardware**: floating-point addition isn't
associative, so different CPUs/GPUs (and different runs) give different results.
That breaks auditing, regulated AI, scientific replication, and on-chain/verifiable AI.
`vajra-detml` is pure-integer fixed-point, so training is **deterministic and identical
on every machine** — verifiable by a single SHA-256 of the weights.

## Measured results (honest)

| model | precision | integer accuracy | float baseline | cross-ISA |
|---|---|---:|---:|---|
| MLP `784→128→10` | Q16.16 | **97.85%** | 98.04% | ✅ 4 ISAs |
| **CNN** `conv8→conv16→fc` | **Q8.24** | **99.02%** | ~99% (same size) | ✅ 4 ISAs |

Both are pure integer (zero float, zero `libm`), trained on real MNIST, with
**byte-identical weights across x86_64 / ARM64 / RISC-V 64 / big-endian s390x**
(verified by SHA-256). Example CNN cross-ISA hash (1-epoch config):

```
x86_64     : a4a6f67d916c278226f88c31131c0dee47a4bb598847d41c15a09c31feab4f82
ARM64      : a4a6f67d916c278226f88c31131c0dee47a4bb598847d41c15a09c31feab4f82
RISC-V 64  : a4a6f67d916c278226f88c31131c0dee47a4bb598847d41c15a09c31feab4f82
s390x (BE) : a4a6f67d916c278226f88c31131c0dee47a4bb598847d41c15a09c31feab4f82
```

## The precision lesson (honest, and the key result)

The CNN **failed at Q16.16**: it peaked at 97.68% then *degraded* to 96.18%, because
16 fraction bits round the tiny conv-layer gradients down to **zero** (conv gradients are
much smaller than an MLP's). Moving to **Q8.24** (24 fraction bits = 256× finer
resolution, 2⁻²⁴ ≈ 6×10⁻⁸) preserved those gradients and the CNN climbed smoothly to
**99.02%** — no BatchNorm needed. Trade-off: Q8.24 has only 8 integer bits (range ±128),
fine for this model but a real limit for larger activations.

## Quick start

```bash
# from the package root
bash scripts/get_mnist.sh          # download MNIST
python3 python/prep_mnist.py       # float baseline + export Q16.16 data
make mlp-train                     # Q16.16 MLP  -> 97.85%, writes vajra_weights.bin
python3 python/vajra_detml.py      # prove Python reproduces the C MLP bit-for-bit
make cnn-train                     # Q8.24 CNN   -> ~99%
# prove the SAME hash on x86/ARM/RISC-V/s390x:
bash scripts/run_crossisa.sh       # MLP
bash scripts/run_crossisa_cnn.sh   # CNN
```

## Why it's deterministic (the method)

- **Fixed-point integers** (`int32` weights, `int64` accumulators): integer add is
  associative → identical on every ISA and every `-O` level.
- **Integer softmax** via base-2 split `e^x = 2^k · 2^f` (Q16.16 degree-3 / Q8.24
  degree-4 polynomial) — no `libm expf()` (which differs in the last bits across platforms).
- **XorShift32 PRNG** for init, shuffle, and stochastic rounding — same stream everywhere.
- **Canonical little-endian serialization** → endian-safe (works on big-endian s390x).
- **Fixed accumulation order** in Conv2D forward/backward → no reduction-order drift.

## Honest scope — what this is and is NOT

- The novel, defensible part is the **determinism**: byte-identical ML training across
  ISAs and both endiannesses, up to **99%** accuracy.
- **99% matches a comparable float CNN — it is NOT absolute MNIST SOTA** (~99.7% needs
  bigger CNNs/ensembles). The claim is "deterministic at 99%", not "best accuracy".
- Cross-ISA results were verified under **QEMU user-mode** (faithful integer emulation),
  not yet on physical ARM/RISC-V/s390x silicon. The full-accuracy run was native x86;
  cross-ISA determinism was verified at a 1-epoch/subset config (determinism is structural).
- Signed right-shift is implementation-defined in C but GCC guarantees arithmetic shift on
  all four targets; use the same compiler family.

## Files

- `src/vajra_detml.c`  — Q16.16 MLP trainer (exports weights + SHA-256)
- `src/vajra_cnn_q24.c` — Q8.24 CNN trainer (full integer forward + backward)
- `python/vajra_detml.py` — numpy inference that reproduces the C MLP bit-for-bit
- `python/prep_mnist.py` — MNIST + float baseline + Q16.16 export
- `scripts/get_mnist.sh`, `scripts/run_crossisa.sh`, `scripts/run_crossisa_cnn.sh`

## License
Dual-licensed: AGPL-3.0 (free, open source; keep your work open including over a network) OR a commercial license for closed-source/proprietary/SaaS use. Commercial: https://github.com/Amanbhaw · https://fiverr.com/amanbhawsar198 — see `LICENSE`.
