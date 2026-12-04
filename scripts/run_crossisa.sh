#!/usr/bin/env bash
# Build the integer trainer for 4 ISAs and check the weight SHA-256 is identical.
# Needs: gcc, aarch64/riscv64/s390x-linux-gnu-gcc, qemu-{aarch64,riscv64,s390x}-static
# Run from the package root AFTER prep_mnist.py has produced train_x.bin/test_x.bin.
set -e
cd "$(dirname "$0")/.."
SRC=src/vajra_detml.c
EP="${1:-1}"   # epochs (1 is enough to prove determinism; larger = slower under QEMU)

gcc               -O2 -std=c11          $SRC -o /tmp/vd_x86
aarch64-linux-gnu-gcc -O2 -std=c11 -static $SRC -o /tmp/vd_arm
riscv64-linux-gnu-gcc -O2 -std=c11 -static $SRC -o /tmp/vd_rv
s390x-linux-gnu-gcc   -O2 -std=c11 -static $SRC -o /tmp/vd_s390x

h(){ grep SHA | awk '{print $NF}'; }
echo "epochs = $EP"
echo "x86_64    : $(/tmp/vd_x86 $EP | h)"
echo "ARM64     : $(qemu-aarch64-static /tmp/vd_arm   $EP | h)"
echo "RISC-V 64 : $(qemu-riscv64-static /tmp/vd_rv    $EP | h)"
echo "s390x(BE) : $(qemu-s390x-static   /tmp/vd_s390x $EP | h)"
echo "-> all four lines must be identical."
