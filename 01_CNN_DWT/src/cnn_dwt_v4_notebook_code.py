"""Verbatim export of the code cells of
notebooks/CNN_DWT_Medical_Encryption_v4_Full_Research.ipynb (Paper 1, CNN-DWT V4).

This file is a read-only listing for browsing and review. It is NOT a refactored module:
cell boundaries are marked, IPython magics are commented out, and nothing else was changed.
The executed notebook is the authoritative implementation. Run the notebook, not this file.
"""

# ======================================================================
# Notebook code cell 1 of 9 (execution count: 1)
# ======================================================================
# [IPython magic, not executed here] %pip -q install medmnist cryptography
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np, torch, random, time, pandas as pd, matplotlib.pyplot as plt
import medmnist
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from skimage.metrics import structural_similarity
from pathlib import Path
SEED=42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
MODE="full" # smoke, pilot, full
FULL=MODE=="full"
EXTENDED=MODE in ("tonight","full")
EPOCHS=30 if FULL else (12 if MODE=="tonight" else (1 if MODE=="smoke" else 5))
LIMIT=10000 if FULL else (4096 if MODE=="tonight" else (128 if MODE=="smoke" else 2048))
TEST_LIMIT=500 if FULL else (128 if MODE=="tonight" else (4 if MODE=="smoke" else 64))
BATCH=64
OUT=Path('cnn_dwt_v4_'+MODE); OUT.mkdir(exist_ok=True)
print(DEVICE, torch.__version__, medmnist.__version__)
import zlib, hashlib, platform, tracemalloc, math
SEEDS=[42,123,2026] if FULL else [42]
RUN_HP_STUDY=EXTENDED # enable before full run for validation-only LR selection
LR=.001
assert MODE in ["smoke","pilot","tonight","full"]

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import os
torch.set_num_threads(2)


# ======================================================================
# Notebook code cell 2 of 9 (execution count: 2)
# ======================================================================
def split(x,axis):
    a=np.take(x,np.arange(0,x.shape[axis],2),axis=axis); b=np.take(x,np.arange(1,x.shape[axis],2),axis=axis)
    d=b-a; return a+d//2,d

def merge(s,d,axis):
    a=s-d//2; b=a+d
    return np.stack((a,b),axis=axis+1 if axis>=0 else axis).reshape(tuple(v*2 if i==axis%a.ndim else v for i,v in enumerate(a.shape)))

def haar(x):
    l,h=split(x.astype(np.int32),1); ll,lh=split(l,0); hl,hh=split(h,0)
    return np.stack([ll,lh,hl,hh])

def ihaar(w):
    return merge(merge(w[0],w[1],0),merge(w[2],w[3],0),1)
for x in [np.zeros((64,64),np.uint8),np.full((64,64),255,np.uint8),np.indices((64,64)).sum(0)%2*255]+[np.random.randint(0,256,(64,64),dtype=np.uint8) for _ in range(100)]:
    assert np.array_equal(x,ihaar(haar(x)))
print('Haar round-trip tests passed')

# ======================================================================
# Notebook code cell 3 of 9 (execution count: 3)
# ======================================================================
def spatial(x): return x.astype(np.int32).reshape(32,2,32,2).transpose(1,3,0,2).reshape(4,32,32)
def ispatial(w): return w.reshape(2,2,32,32).transpose(2,0,3,1).reshape(64,64)
class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Conv2d(4,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,32,3,stride=2,padding=1),nn.ReLU(),nn.Conv2d(32,8,3,padding=1),nn.Tanh())
        self.dec=nn.Sequential(nn.Conv2d(8,32,3,padding=1),nn.ReLU(),nn.Upsample(scale_factor=2,mode='nearest'),nn.Conv2d(32,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,4,3,padding=1),nn.Tanh())
    def forward(self,x):
        z=self.enc(x)*127; z=z+(z.round()-z).detach(); return self.dec(z/127)

def loader(images,transform,shuffle):
    w=np.stack([transform(x) for x in images]).astype(np.float32)/512
    return DataLoader(TensorDataset(torch.from_numpy(w)),batch_size=BATCH,shuffle=shuffle,generator=torch.Generator().manual_seed(SEED))

def train(train_x,val_x,transform):
    torch.manual_seed(SEED); model=AE().to(DEVICE); opt=torch.optim.Adam(model.parameters(),lr=LR); hist=[]; best=float('inf'); state=None; stale=0
    tr=loader(train_x,transform,True); va=loader(val_x,transform,False)
    for epoch in range(EPOCHS):
        model.train(); total=0
        for (x,) in tr:
            x=x.to(DEVICE); opt.zero_grad(); loss=(model(x)-x).abs().mean(); loss.backward(); opt.step(); total+=loss.item()*len(x)
        model.eval(); v=0
        with torch.no_grad():
            for (x,) in va:
                x=x.to(DEVICE); v+=(model(x)-x).abs().mean().item()*len(x)
        v/=len(va.dataset); hist.append((epoch+1,total/len(tr.dataset),v)); print(hist[-1])
        if v<best:
            best=v; state={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}; stale=0
        else: stale+=1
        if stale>=5: break
    model.load_state_dict(state); return model.cpu().eval(),pd.DataFrame(hist,columns=['epoch','train_mae','val_mae'])

# ======================================================================
# Notebook code cell 4 of 9 (execution count: 4)
# ======================================================================
def stream(n,key):
    m=2**32; p=m//3; x=int(key)%m or 1; out=np.empty(n,np.uint32)
    for i in range(n+128):
        y=x if x<m//2 else m-1-x
        x=(y*m//p if y<p else (y-p)*m//(m//2-p))%m
        if i>=128: out[i-128]=x
    return out

def cipher(data,key=123456789,reverse=False):
    a=np.frombuffer(data,dtype=np.uint8).copy(); n=len(a); s=stream(2*n,key); perm=np.argsort(s[:n],kind='stable'); k=(s[n:]>>24).astype(np.uint8)
    if not reverse:
        b=np.bitwise_xor(a[perm],k); b=np.bitwise_xor.accumulate(b); b=np.bitwise_xor.accumulate(b[::-1])[::-1]; return b.tobytes()
    b=a.copy(); b[:-1]=a[:-1]^a[1:]; a=b.copy(); a[1:]=b[1:]^b[:-1]; a^=k; out=np.empty_like(a); out[perm]=a; return out.tobytes()
for size in [1,64,4096,12288]:
    x=np.random.bytes(size); assert cipher(cipher(x),reverse=True)==x


legacy_cipher=cipher
from functools import lru_cache
@lru_cache(maxsize=32)
def schedule(n,key):
    s=stream(2*n,key); return np.argsort(s[:n],kind='stable'),(s[n:]>>24).astype(np.uint8)
def cipher(data,key=123456789,reverse=False,kind='v2'):
    if kind=='v1': return legacy_cipher(data,key,reverse)
    a=np.frombuffer(data,np.uint8).copy(); n=len(a)
    if kind=='reference':
        k=np.frombuffer(hashlib.shake_256(int(key).to_bytes(8,'little')).digest(n),np.uint8); return (a^k).tobytes()
    perm,k=schedule(n,key)
    if not reverse:
        b=a[perm]^k; b=np.cumsum(b,dtype=np.uint64).astype(np.uint8); b=np.cumsum(b[::-1],dtype=np.uint64).astype(np.uint8)[::-1]; return b.tobytes()
    b=a.copy(); b[:-1]=a[:-1]-a[1:]; a=b.copy(); a[1:]=b[1:]-b[:-1]; a^=k; out=np.empty_like(a); out[perm]=a; return out.tobytes()
def predict(model,z):
    with torch.no_grad(): return (model.dec(torch.from_numpy(z.astype(np.float32))[None]/127)[0]*512).round().numpy().astype(np.int32)


def pack2(x,tf,model=None,constant=None,raw=False):
    if raw:return x.tobytes(),None,None
    w=tf(x)
    if constant is not None:
        pred=np.broadcast_to(constant,w.shape); r=w-pred; return r.astype('<i2').tobytes(),r,pred
    if model is None:return w.astype('<i2').tobytes(),None,None
    with torch.no_grad(): z=(model.enc(torch.from_numpy(w.astype(np.float32))[None]/512)[0]*127).round().numpy().astype(np.int8)
    pred=predict(model,z); r=w-pred; assert np.max(np.abs(r))<32768
    return z.tobytes()+r.astype('<i2').tobytes(),r,pred
def unpack2(data,inv,model=None,constant=None,raw=False):
    if raw:return np.frombuffer(data,np.uint8).reshape(64,64)
    if model is None:
        w=np.frombuffer(data,'<i2').astype(np.int32).reshape(4,32,32)
        if constant is not None:w=w+constant
    else:
        z=np.frombuffer(data[:2048],np.int8).reshape(8,16,16); r=np.frombuffer(data[2048:],'<i2').astype(np.int32).reshape(4,32,32); w=predict(model,z)+r
    return inv(w)
for kind in ['v1','v2','reference']:
    for n in [1,64,4096,10240]:
        for key in [42,123456789]:
            p=np.random.bytes(n); assert cipher(cipher(p,key,kind=kind),key,True,kind)==p
for tf,inv in [(haar,ihaar),(spatial,ispatial)]:
    x=np.random.randint(0,256,(64,64),dtype=np.uint8); m=AE().eval(); p,r,pred=pack2(x,tf,m); assert len(p)==10240 and np.array_equal(x,unpack2(p,inv,m)); assert np.array_equal(x,unpack2(zlib.decompress(zlib.compress(p)),inv,m))
print('V2 round-trip tests passed')


# ======================================================================
# Notebook code cell 5 of 9 (execution count: 5)
# ======================================================================
def entropy(a):
    _,cnt=np.unique(a,return_counts=True); p=cnt/cnt.sum(); return float(-(p*np.log2(p)).sum())
def corr(a,b):
    a=a.ravel(); b=b.ravel(); return float(np.corrcoef(a,b)[0,1]) if a.std()>0 and b.std()>0 else np.nan


def psnr(x,y):
    mse=np.mean((x.astype(float)-y.astype(float))**2); return float('inf') if mse==0 else 10*np.log10(255**2/mse)
def evaluate2(x,tf,inv,model,constant,raw,kind,key,rng,probes):
    t=time.perf_counter(); p,r,pred=pack2(x,tf,model,constant,raw); ct=cipher(p,key,kind=kind); enc=time.perf_counter()-t
    t=time.perf_counter(); rec=unpack2(cipher(ct,key,True,kind),inv,model,constant,raw); dec=time.perf_counter()-t
    assert np.array_equal(x,rec)
    a=np.frombuffer(ct,np.uint8); g=a.reshape(-1,64); matched=a[rng.choice(len(a),4096,replace=False)]; diffs=[]
    for pos in probes:
        y=x.copy(); v=int(y.flat[pos]); y.flat[pos]=v+1 if v<255 else 254
        b=np.frombuffer(cipher(pack2(y,tf,model,constant,raw)[0],key,kind=kind),np.uint8); diffs.append((100*np.mean(a!=b),100*np.mean(np.abs(a.astype(float)-b))/255))
    if tf is haar_predict: r=tf(x)
    compressed=zlib.compress(p,6); assert zlib.decompress(compressed)==p
    approx=np.clip(inv(pred),0,255).astype(np.uint8) if pred is not None else None
    pairs=[(g[:,:-1],g[:,1:]),(g[:-1],g[1:]),(g[:-1,:-1],g[1:,1:])]; cs=[corr(u,v) for u,v in pairs]
    metrics=dict(exact=True,mse=0,psnr=psnr(x,rec),ssim=structural_similarity(x,rec.astype(np.uint8),data_range=255),entropy=entropy(a),entropy_matched=entropy(matched),corr_h=cs[0],corr_v=cs[1],corr_d=cs[2],abs_corr_mean=np.mean(np.abs(cs)),npcr=np.mean(diffs,axis=0)[0],uaci=np.mean(diffs,axis=0)[1],bytes=len(p),zlib_bytes=len(compressed),enc_s=enc,dec_s=dec,residual_mae=np.mean(np.abs(r)) if r is not None else np.nan,residual_entropy=entropy(r) if r is not None else np.nan,pred_psnr=psnr(x,approx) if approx is not None else np.nan,pred_ssim=structural_similarity(x,approx,data_range=255) if approx is not None else np.nan,parameters=sum(t.numel() for t in model.parameters()) if model is not None else 0)
    return metrics,g,rec,diffs

# Causal horizontal predictor on each wavelet subband; first column stored unchanged.
def haar_predict(x):
    w=haar(x); r=w.copy(); r[:,:,1:]=w[:,:,1:]-w[:,:,:-1]; return r
def ihaar_predict(r):
    return ihaar(np.cumsum(r,axis=2,dtype=np.int32))
for x in [np.zeros((64,64),np.uint8),np.random.default_rng(42).integers(0,256,(64,64),dtype=np.uint8)]:
    assert np.array_equal(x,ihaar_predict(haar_predict(x)))


# ======================================================================
# Notebook code cell 6 of 9 (execution count: 7)
# ======================================================================
import os
from pathlib import Path

DATA_ROOT = Path("/root/.medmnist")
DATA_ROOT.mkdir(parents=True, exist_ok=True)

for flag in ["octmnist", "organamnist", "tissuemnist"]:
    path = DATA_ROOT / f"{flag}_64.npz"

    if path.exists():
        print(f"AVAILABLE: {path.name}")
        print(f"Size: {path.stat().st_size / 1024**2:.2f} MB")
    else:
        print(f"MISSING: {path.name}")

# ======================================================================
# Notebook code cell 7 of 9 (execution count: 8)
# ======================================================================
import medmnist
import subprocess
import hashlib
from pathlib import Path

DATA_ROOT = Path("/root/.medmnist")
DATA_ROOT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    "octmnist",
    "organamnist",
    "tissuemnist"
]

def get_md5(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()

for flag in DATASETS:

    path = DATA_ROOT / f"{flag}_64.npz"
    temp = DATA_ROOT / f"{flag}_64.npz.part"

    url = medmnist.INFO[flag]["url_64"]
    expected_md5 = medmnist.INFO[flag]["MD5_64"]

    print(f"\n{'=' * 60}")
    print(f"Dataset: {flag.upper()}")

    if path.exists():
        if get_md5(path) == expected_md5:
            print("Already downloaded and verified.")
            continue

    print("Downloading dataset...")

    result = subprocess.run([
        "wget",
        "-4",
        "--continue",
        "--tries=3",
        "--timeout=30",
        "--progress=bar:force",
        "-O", str(temp),
        url
    ])

    if result.returncode != 0:
        raise RuntimeError(f"Download failed: {flag}")

    actual_md5 = get_md5(temp)

    if actual_md5 != expected_md5:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch: {flag}")

    temp.replace(path)

    print(f"VERIFIED: {path.name}")
    print(f"Size: {path.stat().st_size / 1024**2:.2f} MB")

print("\n" + "=" * 60)
print("ALL THREE DATASETS ARE READY")
print("=" * 60)

# ======================================================================
# Notebook code cell 8 of 9 (execution count: 9)
# ======================================================================
# ============================================================
# FULL TRAINING, HYPERPARAMETER SELECTION AND EVALUATION
# ============================================================

# ------------------------------------------------------------
# 1. Dataset loading from verified local files
# ------------------------------------------------------------

def get_data(flag, split, limit):

    cls = getattr(
        medmnist,
        medmnist.INFO[flag]["python_class"]
    )

    ds = cls(
        split=split,
        size=64,
        root="/root/.medmnist",
        download=False
    )

    imgs = ds.imgs

    assert imgs.ndim == 3
    assert imgs.shape[1:] == (64, 64)
    assert imgs.dtype == np.uint8

    ids = np.random.default_rng(
        42 if split in ("val", "test") else SEED
    ).choice(
        len(imgs),
        min(limit, len(imgs)),
        replace=False
    )

    return imgs[ids], ids


# ------------------------------------------------------------
# 2. Initialize experimental records
# ------------------------------------------------------------

rows = []
differential = []
hp = []

print("=" * 70)
print("CNN + DWT MEDICAL IMAGE ENCRYPTION")
print("FULL RESEARCH EXPERIMENT")
print("=" * 70)

print("Mode:", MODE)
print("Seeds:", SEEDS)
print("Training limit:", LIMIT)
print("Test limit:", TEST_LIMIT)
print("Maximum epochs:", EPOCHS)


# ------------------------------------------------------------
# 3. Multiple-seed experiments
# ------------------------------------------------------------

for SEED in SEEDS:

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print("\n" + "=" * 70)
    print(f"RANDOM SEED: {SEED}")
    print("=" * 70)

    for flag in [
        "octmnist",
        "organamnist",
        "tissuemnist"
    ]:

        print("\n" + "-" * 70)
        print(f"DATASET: {flag.upper()}")
        print("-" * 70)

        # ----------------------------------------------------
        # 4. Load training, validation and test partitions
        # ----------------------------------------------------

        tr, ti = get_data(
            flag, "train", LIMIT
        )

        va, vi = get_data(
            flag,
            "val",
            min(LIMIT, 2000 if EXTENDED else 1024)
        )

        te, ei = get_data(
            flag, "test", TEST_LIMIT
        )

        print("Training images:", len(tr))
        print("Validation images:", len(va))
        print("Test images:", len(te))

        prefix = f"{flag}_{SEED}"

        np.savez(
            OUT / f"{prefix}_indices.npz",
            train=ti,
            val=vi,
            test=ei
        )

        models = {}

        # ----------------------------------------------------
        # 5. Train wavelet and spatial CNN models
        # ----------------------------------------------------

        for name, tf in [
            ("wavelet", haar),
            ("spatial", spatial)
        ]:

            print(f"\nTraining domain: {name.upper()}")

            LR = 0.001

            # ------------------------------------------------
            # 6. Hyperparameter selection
            # ------------------------------------------------

            if RUN_HP_STUDY:

                original_epochs = EPOCHS
                EPOCHS = 3
                scores = []

                print("Starting learning-rate study...")

                for LR in [0.0001, 0.0005, 0.001]:

                    print(f"\nTesting learning rate: {LR}")

                    _, h = train(tr, va, tf)

                    score = h.val_mae.min()

                    scores.append((score, LR))

                    hp.append(dict(
                        dataset=flag,
                        seed=SEED,
                        domain=name,
                        lr=LR,
                        val_mae=score
                    ))

                    print(
                        f"LR={LR}, "
                        f"Best validation MAE={score:.8f}"
                    )

                LR = min(scores)[1]
                EPOCHS = original_epochs

                print(f"\nSelected learning rate: {LR}")

            # ------------------------------------------------
            # 7. Full model training
            # ------------------------------------------------

            print(f"Starting full training: {name}")
            print(f"Maximum epochs: {EPOCHS}")

            model, hist = train(tr, va, tf)

            models[name] = model

            torch.save(
                model.state_dict(),
                OUT / f"{prefix}_{name}.pt"
            )

            hist.to_csv(
                OUT / f"{prefix}_{name}_history.csv",
                index=False
            )

            hist.plot(
                x="epoch",
                y=["train_mae", "val_mae"]
            )

            plt.ylabel("Normalized MAE")
            plt.title(f"{prefix} {name}")

            plt.savefig(
                OUT / f"{prefix}_{name}_training.png",
                dpi=300,
                bbox_inches="tight"
            )

            plt.close()

            print(f"Model saved: {prefix}_{name}.pt")

        # ----------------------------------------------------
        # 8. Deterministic and untrained baselines
        # ----------------------------------------------------

        constant = np.median(
            np.stack([haar(x) for x in tr]),
            axis=(0, 2, 3)
        ).astype(np.int32).reshape(4, 1, 1)

        np.save(
            OUT / f"{prefix}_constant.npy",
            constant
        )

        torch.manual_seed(SEED)

        untrained = AE().eval()

        # ----------------------------------------------------
        # 9. Comparative and ablation configurations
        # ----------------------------------------------------

        variants = [

            (
                "chaos_only",
                spatial,
                ispatial,
                None,
                None,
                True,
                "v2"
            ),

            (
                "dwt_chaos",
                haar,
                ihaar,
                None,
                None,
                False,
                "v2"
            ),

            (
                "spatial_cnn",
                spatial,
                ispatial,
                models["spatial"],
                None,
                False,
                "v2"
            ),

            (
                "untrained_dwt_cnn",
                haar,
                ihaar,
                untrained,
                None,
                False,
                "v2"
            ),

            (
                "trained_dwt_cnn",
                haar,
                ihaar,
                models["wavelet"],
                None,
                False,
                "v2"
            ),

            (
                "deterministic_dwt",
                haar,
                ihaar,
                None,
                constant,
                False,
                "v2"
            ),

            (
                "legacy_diffusion",
                haar,
                ihaar,
                models["wavelet"],
                None,
                False,
                "v1"
            ),

            (
                "shake_reference",
                spatial,
                ispatial,
                None,
                None,
                True,
                "reference"
            ),

            (
                "dwt_neighbor_predictor",
                haar_predict,
                ihaar_predict,
                None,
                None,
                False,
                "v2"
            )
        ]

        # ----------------------------------------------------
        # 10. Evaluate comparative configurations
        # ----------------------------------------------------

        for name, tf, inv, model, con, raw, kind in variants:

            print(f"\nEvaluating: {name}")

            for j, x in enumerate(te):

                rng = np.random.default_rng(
                    SEED + int(ei[j])
                )

                key = int(
                    rng.integers(1, 2**32)
                )

                probes = rng.choice(
                    4096,
                    8 if FULL else (4 if EXTENDED else 2),
                    replace=False
                )

                metrics, g, rec, diffs = evaluate2(
                    x,
                    tf,
                    inv,
                    model,
                    con,
                    raw,
                    kind,
                    key,
                    rng,
                    probes
                )

                rows.append(dict(
                    dataset=flag,
                    seed=SEED,
                    variant=name,
                    test_index=int(ei[j]),
                    key=key,
                    **metrics
                ))

                # --------------------------------------------
                # 11. Differential sensitivity measurements
                # --------------------------------------------

                for pos, (npcr, uaci) in zip(
                    probes, diffs
                ):

                    differential.append(dict(
                        dataset=flag,
                        seed=SEED,
                        variant=name,
                        test_index=int(ei[j]),
                        key=key,
                        position=int(pos),
                        npcr=npcr,
                        uaci=uaci
                    ))

                # --------------------------------------------
                # 12. Generate reconstruction figures
                # --------------------------------------------

                if j == 0 and name == "trained_dwt_cnn":

                    fig, ax = plt.subplots(
                        1, 5,
                        figsize=(14, 3)
                    )

                    images = [
                        x,
                        g,
                        rec,
                        np.abs(x.astype(int) - rec)
                    ]

                    titles = [
                        "Original",
                        "Cipher byte raster",
                        "Decrypted",
                        "Absolute error"
                    ]

                    for a, img, title in zip(
                        ax[:4], images, titles
                    ):

                        a.imshow(
                            img,
                            cmap="gray",
                            vmin=0,
                            vmax=255
                        )

                        a.set_title(title)
                        a.axis("off")

                    ax[4].hist(
                        g.ravel(),
                        bins=256,
                        range=(0, 256)
                    )

                    ax[4].set_title("Cipher histogram")

                    fig.tight_layout()

                    fig.savefig(
                        OUT / f"{prefix}_example.png",
                        dpi=300
                    )

                    plt.close(fig)

                    # ----------------------------------------
                    # 13. Directional correlation plots
                    # ----------------------------------------

                    fig, ax = plt.subplots(
                        1, 3,
                        figsize=(10, 3)
                    )

                    pairs = [
                        (g[:, :-1], g[:, 1:]),
                        (g[:-1], g[1:]),
                        (g[:-1, :-1], g[1:, 1:])
                    ]

                    labels = [
                        "Horizontal",
                        "Vertical",
                        "Diagonal"
                    ]

                    for a, (u, v), label in zip(
                        ax, pairs, labels
                    ):

                        a.scatter(
                            u.ravel(),
                            v.ravel(),
                            s=1,
                            alpha=0.2
                        )

                        a.set_title(label)

                    fig.tight_layout()

                    fig.savefig(
                        OUT / f"{prefix}_correlation.png",
                        dpi=300
                    )

                    plt.close(fig)

                # --------------------------------------------
                # Evaluation progress
                # --------------------------------------------

                if (
                    (j + 1) % 100 == 0
                    or (j + 1) == len(te)
                ):

                    print(
                        f"{name}: "
                        f"{j + 1}/{len(te)} images"
                    )

            # Save intermediate experimental records

            pd.DataFrame(rows).to_csv(
                OUT / "per_image.csv",
                index=False
            )

            pd.DataFrame(differential).to_csv(
                OUT / "differential.csv",
                index=False
            )

            print(f"Completed evaluation: {name}")

        # ----------------------------------------------------
        # 14. AES-256-GCM authenticated encryption reference
        # ----------------------------------------------------

        print("\nEvaluating AES-256-GCM reference...")

        aes = AESGCM(
            AESGCM.generate_key(bit_length=256)
        )

        for j, x in enumerate(te):

            nonce = os.urandom(12)

            t = time.perf_counter()

            ct = aes.encrypt(
                nonce,
                x.tobytes(),
                None
            )

            enc = time.perf_counter() - t

            t = time.perf_counter()

            recovered = aes.decrypt(
                nonce,
                ct,
                None
            )

            dec = time.perf_counter() - t

            assert recovered == x.tobytes()

            a = np.frombuffer(
                ct[:-16],
                np.uint8
            )

            rows.append(dict(
                dataset=flag,
                seed=SEED,
                variant="aes_gcm_reference",
                test_index=int(ei[j]),
                exact=True,
                mse=0,
                psnr=float("inf"),
                ssim=1.0,
                entropy=entropy(a),
                entropy_matched=entropy(a),
                bytes=len(ct) + len(nonce),
                enc_s=enc,
                dec_s=dec,
                parameters=0
            ))

        # ----------------------------------------------------
        # 15. Save intermediate dataset results
        # ----------------------------------------------------

        pd.DataFrame(rows).to_csv(
            OUT / "per_image.csv",
            index=False
        )

        pd.DataFrame(hp).to_csv(
            OUT / "hp_study.csv",
            index=False
        )

        print("\n" + "=" * 70)
        print(f"COMPLETED: {prefix}")
        print(f"Evaluation records: {len(rows)}")
        print(f"Differential records: {len(differential)}")
        print("=" * 70)


# ------------------------------------------------------------
# 16. Final statistical summaries
# ------------------------------------------------------------

results = pd.DataFrame(rows)

cols = [
    x
    for x in results.select_dtypes(
        include="number"
    ).columns
    if x not in [
        "seed",
        "test_index",
        "key"
    ]
]

summary = results.groupby(
    ["dataset", "variant"]
)[cols].mean()

summary.to_csv(
    OUT / "summary.csv"
)

results.groupby(
    ["dataset", "variant", "seed"]
)[cols].mean().to_csv(
    OUT / "per_seed.csv"
)

results.groupby(
    ["dataset", "variant"]
)[cols].std().to_csv(
    OUT / "image_std.csv"
)

pd.DataFrame(hp).to_csv(
    OUT / "hp_study.csv",
    index=False
)


# ------------------------------------------------------------
# 17. Final execution summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FULL TRAINING AND EVALUATION COMPLETED")
print("=" * 70)

print("Total evaluation records:", len(rows))
print("Total differential records:", len(differential))
print("Hyperparameter records:", len(hp))
print("Exact reconstructions:", results["exact"].sum())
print("Output directory:", OUT)

display(summary)

# ======================================================================
# Notebook code cell 9 of 9 (execution count: None)
# ======================================================================
# Distribution summaries and provenance
import shutil, json
D=pd.DataFrame(differential)
D.groupby(['dataset','variant']).agg(npcr_mean=('npcr','mean'),npcr_min=('npcr','min'),npcr_p05=('npcr',lambda x:x.quantile(.05)),npcr_std=('npcr','std'),uaci_mean=('uaci','mean'),uaci_min=('uaci','min'),uaci_p05=('uaci',lambda x:x.quantile(.05)),uaci_std=('uaci','std')).to_csv(OUT/'differential_distribution.csv')
seed_means=results.groupby(['dataset','variant','seed'])[cols].mean()
seed_means.groupby(level=[0,1]).std().to_csv(OUT/'between_seed_std.csv')
(OUT/'config.json').write_text(json.dumps(dict(mode=MODE,validation_test_subset_seed=42,seeds=SEEDS,epochs=EPOCHS,train_limit=LIMIT,test_limit=TEST_LIMIT,batch=BATCH,torch=torch.__version__,medmnist=medmnist.__version__,device=DEVICE,python=platform.python_version(),hp=RUN_HP_STUDY,gpu=torch.cuda.get_device_name(0) if DEVICE=='cuda' else None),indent=2))
assert len(results)==len(SEEDS)*3*10*TEST_LIMIT
assert results['exact'].all()
assert len(D)==len(SEEDS)*3*9*TEST_LIMIT*(8 if FULL else (4 if EXTENDED else 2))
shutil.make_archive(str(OUT),'zip',OUT); print('Saved',str(OUT)+'.zip')
