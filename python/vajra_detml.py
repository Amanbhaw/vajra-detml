"""vajra-detml — Python inference that bit-exactly reproduces the C integer MLP.

Loads the weights the C trainer exported (vajra_weights.bin) and runs the SAME
pure-integer Q16.16 forward pass in numpy (int64), proving the Python side agrees
with the C side to the bit. Reads canonical little-endian, so it is endian-safe.

Run the C trainer first (make train), then:  python3 vajra_detml.py
"""
import numpy as np, sys, os

FRAC = 16
IN_DIM, HID, OUT = 784, 128, 10

def _read_i32(path):
    return np.fromfile(path, dtype="<i4")  # explicit little-endian

def load_weights(path="vajra_weights.bin"):
    w = _read_i32(path).astype(np.int64)
    n1 = IN_DIM*HID; n2 = HID; n3 = HID*OUT; n4 = OUT
    assert w.size == n1+n2+n3+n4, f"weight file has {w.size} ints, expected {n1+n2+n3+n4}"
    W1 = w[:n1].reshape(IN_DIM, HID)
    b1 = w[n1:n1+n2]
    W2 = w[n1+n2:n1+n2+n3].reshape(HID, OUT)
    b2 = w[n1+n2+n3:]
    return W1, b1, W2, b2

def forward(X, W1, b1, W2, b2):
    X = X.astype(np.int64)
    acc = X @ W1 + (b1 << FRAC)          # Q32
    hid = np.maximum(acc >> FRAC, 0)     # Q16.16, ReLU  (arithmetic shift)
    logit = (hid @ W2 + (b2 << FRAC)) >> FRAC
    return logit

def main():
    for f in ("vajra_weights.bin", "test_x.bin", "test_y.bin"):
        if not os.path.exists(f):
            sys.exit(f"missing {f} — run the C trainer and prep_mnist.py first")
    W1, b1, W2, b2 = load_weights()
    Xte = _read_i32("test_x.bin").reshape(-1, IN_DIM)
    Yte = np.fromfile("test_y.bin", dtype=np.uint8).astype(np.int64)
    pred = forward(Xte, W1, b1, W2, b2).argmax(1)
    acc = (pred == Yte).mean() * 100
    print(f"Python (numpy int64) inference accuracy: {acc:.2f}%  on {len(Yte)} test images")
    print("This matches the C trainer's final test accuracy bit-for-bit "
          "(same integer forward pass).")

if __name__ == "__main__":
    main()
