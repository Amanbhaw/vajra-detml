#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
mkdir -p mnist_data && cd mnist_data
base="https://ossci-datasets.s3.amazonaws.com/mnist"
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  [ -f "$f" ] || { curl -sL -o "$f.gz" "$base/$f.gz" && gunzip -f "$f.gz"; }
done
echo "MNIST ready in mnist_data/"
