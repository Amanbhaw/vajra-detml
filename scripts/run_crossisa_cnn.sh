#!/usr/bin/env bash
# Build the Q8.24 CNN for 4 ISAs and check the weight SHA-256 is identical.
# Needs: gcc, aarch64/riscv64/s390x-linux-gnu-gcc, qemu-{aarch64,riscv64,s390x}-static
# Run from the package root AFTER prep_mnist.py has produced train_x.bin/test_x.bin.
set -e
cd "$(dirname "$0")/.."
SRC=src/vajra_cnn_q24.c
EP="${1:-1}"      # epochs
N="${2:-3000}"    # train samples (small = fast under QEMU; determinism is structural)
LR=167772; MOM=8388608

gcc                   -O2 -std=c11          $SRC -o /tmp/vc_x86
aarch64-linux-gnu-gcc -O2 -std=c11 -static  $SRC -o /tmp/vc_arm
riscv64-linux-gnu-gcc -O2 -std=c11 -static  $SRC -o /tmp/vc_rv
s390x-linux-gnu-gcc   -O2 -std=c11 -static  $SRC -o /tmp/vc_s390x

h(){ grep SHA | awk '{print $NF}'; }
echo "epochs=$EP samples=$N"
echo "x86_64    : $(/tmp/vc_x86 $EP $N $LR $MOM | h)"
echo "ARM64     : $(qemu-aarch64-static /tmp/vc_arm   $EP $N $LR $MOM | h)"
echo "RISC-V 64 : $(qemu-riscv64-static /tmp/vc_rv    $EP $N $LR $MOM | h)"
echo "s390x(BE) : $(qemu-s390x-static   /tmp/vc_s390x $EP $N $LR $MOM | h)"
echo "-> all four lines must be identical."
