import numpy as np, struct, time, os
import os as _os; _os.chdir(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
D="mnist_data/"
def load_imgs(p):
    with open(p,'rb') as f:
        magic,n,r,c=struct.unpack('>IIII',f.read(16))
        return np.frombuffer(f.read(),dtype=np.uint8).reshape(n,r*c)
def load_lbls(p):
    with open(p,'rb') as f:
        magic,n=struct.unpack('>II',f.read(8))
        return np.frombuffer(f.read(),dtype=np.uint8)
Xtr=load_imgs(D+"train-images-idx3-ubyte").astype(np.float64)/255.0
Ytr=load_lbls(D+"train-labels-idx1-ubyte").astype(np.int64)
Xte=load_imgs(D+"t10k-images-idx3-ubyte").astype(np.float64)/255.0
Yte=load_lbls(D+"t10k-labels-idx1-ubyte").astype(np.int64)
print(f"loaded: train {Xtr.shape} test {Xte.shape}")

rng=np.random.default_rng(0)
H=128; C=10; D_in=784
W1=(rng.standard_normal((D_in,H))*np.sqrt(2/D_in)).astype(np.float32)
b1=np.zeros(H,np.float32); W2=(rng.standard_normal((H,C))*np.sqrt(2/H)).astype(np.float32); b2=np.zeros(C,np.float32)
vW1=np.zeros_like(W1);vb1=np.zeros_like(b1);vW2=np.zeros_like(W2);vb2=np.zeros_like(b2)
lr=0.1;mom=0.9;bs=64;EP=15
Xtr32=Xtr.astype(np.float32);Xte32=Xte.astype(np.float32)
def fwd(X):
    h=np.maximum(0,X@W1+b1); z=h@W2+b2
    z=z-z.max(1,keepdims=True); e=np.exp(z); p=e/e.sum(1,keepdims=True); return h,p
t0=time.time(); acc=0
for ep in range(EP):
    idx=rng.permutation(len(Xtr32))
    for i in range(0,len(idx),bs):
        b=idx[i:i+bs]; X=Xtr32[b]; y=Ytr[b]
        h,p=fwd(X); dz=p.copy(); dz[np.arange(len(b)),y]-=1; dz/=len(b)
        gW2=h.T@dz; gb2=dz.sum(0); dh=(dz@W2.T)*(h>0); gW1=X.T@dh; gb1=dh.sum(0)
        for P,g,v in [(W2,gW2,vW2),(b2,gb2,vb2),(W1,gW1,vW1),(b1,gb1,vb1)]:
            v*=mom; v-=lr*g; P+=v
    _,pte=fwd(Xte32); acc=(pte.argmax(1)==Yte).mean()
    print(f"  float ep{ep+1:2d} test acc {acc*100:.2f}%")
print(f"FLOAT BASELINE test accuracy: {acc*100:.2f}%  ({time.time()-t0:.0f}s)")

Q=65536
def q16(a): return np.round(a*Q).astype(np.int64).clip(-2**31,2**31-1).astype('<i4')
q16(Xtr).tofile("train_x.bin"); Ytr.astype(np.uint8).tofile("train_y.bin")
q16(Xte).tofile("test_x.bin");  Yte.astype(np.uint8).tofile("test_y.bin")
print("exported Q16.16 data: train_x.bin test_x.bin (+labels)")
