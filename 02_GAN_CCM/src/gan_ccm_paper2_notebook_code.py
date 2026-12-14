"""Verbatim export of the code cells of
notebooks/GAN_CCM_Paper2_Final_MultiSeed_EXECUTED.ipynb (Paper 2, GAN + Logistic map + CCM, notebook P2-final-multiseed-1.0).

Read-only listing for browsing and review. It is NOT a refactored module: cell boundaries are marked,
IPython magics (if any) are commented out, and nothing else was changed. Run the notebook, not this file.
"""

# ======================================================================
# Notebook code cell 1 of 27 (execution count: 1)
# ======================================================================
import sys, subprocess, importlib, os
def _ensure(pkg, import_name=None):
    try:
        importlib.import_module(import_name or pkg)
    except ImportError:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])
_ensure('medmnist>=3.0.1', 'medmnist')
_ensure('scikit-learn', 'sklearn')

import json, time, math, random, shutil, zipfile, platform, copy, hashlib, glob, datetime, io, traceback
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image
import medmnist
from medmnist import INFO
import scipy
from scipy import stats
import sklearn
from sklearn import metrics as skm

IN_COLAB = 'google.colab' in sys.modules
plt.rcParams.update({'figure.dpi': 100, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'font.size': 8,
                     'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'DejaVu Sans'})
NOTEBOOK_VERSION = 'P2-final-multiseed-1.0'   # 1.0.1: RNG-state restore fix (CPU ByteTensor)
print('Python', platform.python_version(), '| torch', torch.__version__, '| CUDA', torch.version.cuda,
      '| cuDNN', torch.backends.cudnn.version(), '| medmnist', medmnist.__version__, '| numpy', np.__version__)

# ======================================================================
# Notebook code cell 2 of 27 (execution count: 2)
# ======================================================================
RUN_MODE = os.environ.get('P2_RUN_MODE', 'final')        # 'final' (default) or 'smoke'
assert RUN_MODE in ('final', 'smoke'), RUN_MODE

# ---------------- approved scientific settings (identical to notebook v2 (3), configuration H4)
SCI = dict(
    datasets=['breastmnist', 'pneumoniamnist', 'dermamnist'], img_size=64,
    epochs=50, batch_size=32, lr=2e-4, betas=[0.5, 0.999],
    lam_adv=0.1, lam_rec=20.0, lam_ssim=5.0, adv_warmup_frac=0.4,          # H4
    base_ch=32, n_res=2, use_ste=True, use_amp=True, bn_recalibrate=True, bn_recal_images=512,
    d_on_quantized=True, checkpoint_rule='best validation PSNR (stored 8-bit path) over all epochs',
    seeds=[42, 43, 44], configs=['M01', 'M02', 'M03', 'M04', 'M05', 'M06', 'M07'],
    chaos_key=dict(x0=0.3141592653589793, mu=3.99, k_digits=14, transient=1000, S=97,
                   cat_a=5, cat_b=7, cat_iters=12, rounds=3),
    n_npcr_pairs=200, npcr_pair_seed=42, n_trace_images=4, n_save_images=16,
    sensitivity=dict(levels=[0.0, 1e-4, 1e-3, 1e-2, 1e-1], perturb_seeds=[1001, 1002, 1003],
                     key_delta_x0=1e-10),
    classifier=dict(arch='SmallCNN', epochs=40, batch_size=128, lr=1e-3, weight_decay=1e-4, seed=2026,
                    select_by='validation AUC'),
    timing=dict(batch_size=256, warmup_batches=3, repeats=10, seed_for_timing=42),
    hp_study='completed earlier (8 configurations x 3 seeds x 50 epochs, BreastMNIST validation); H4 selected; NOT repeated',
)
SMOKE_OVERRIDES = dict(epochs=2, seeds=[42, 43], n_npcr_pairs=8, n_trace_images=2, n_save_images=4,
                       sensitivity=dict(levels=[0.0, 1e-2], perturb_seeds=[1001], key_delta_x0=1e-10),
                       classifier=dict(SCI['classifier'], epochs=2), timing=dict(SCI['timing'], repeats=2))
CFG = copy.deepcopy(SCI)
if RUN_MODE == 'smoke':
    CFG.update(copy.deepcopy(SMOKE_OVERRIDES))
CFG['run_mode'] = RUN_MODE

def validate_final_config(c):
    errs = []
    def need(cond, msg):
        if not cond: errs.append(msg)
    need(c['run_mode'] == 'final', 'run_mode must be final')
    need(c['epochs'] == 50, f"epochs must be 50, got {c['epochs']}")
    need(c['seeds'] == [42, 43, 44], f"seeds must be [42, 43, 44], got {c['seeds']}")
    need((c['lam_adv'], c['lam_rec'], c['lam_ssim'], c['adv_warmup_frac']) == (0.1, 20.0, 5.0, 0.4), 'loss weights must be H4 (0.1, 20, 5, 0.4)')
    need(c['datasets'] == ['breastmnist', 'pneumoniamnist', 'dermamnist'], 'datasets changed')
    need(c['img_size'] == 64 and c['batch_size'] == 32 and c['lr'] == 2e-4 and c['betas'] == [0.5, 0.999], 'training settings changed')
    need(c['base_ch'] == 32 and c['n_res'] == 2, 'architecture changed')
    need(c['use_ste'] and c['bn_recalibrate'] and c['d_on_quantized'], 'V2 procedure switches changed')
    need(c['chaos_key'] == SCI['chaos_key'], 'chaotic key changed')
    need(c['n_npcr_pairs'] == 200, 'NPCR pairs must be 200')
    need(c['sensitivity']['levels'] == [0.0, 1e-4, 1e-3, 1e-2, 1e-1], 'sensitivity levels changed')
    if errs:
        raise ValueError('FINAL CONFIGURATION REJECTED:\n  - ' + '\n  - '.join(errs))

if RUN_MODE == 'final':
    validate_final_config(CFG)

FINGERPRINT = hashlib.sha256(json.dumps(CFG, sort_keys=True).encode()).hexdigest()
EXP_ID = ('P2MS-' if RUN_MODE == 'final' else 'P2SMOKE-') + FINGERPRINT[:12]
WARMUP_EPOCHS = int(round(CFG['adv_warmup_frac'] * CFG['epochs']))
print(json.dumps(CFG, indent=1))
print(f'\nRUN_MODE {RUN_MODE} | experiment {EXP_ID} | fingerprint {FINGERPRINT}')
print(f"epochs {CFG['epochs']} (warm-up {WARMUP_EPOCHS}, adversarial {CFG['epochs'] - WARMUP_EPOCHS}) | seeds {CFG['seeds']}")

# ======================================================================
# Notebook code cell 3 of 27 (execution count: 3)
# ======================================================================
if RUN_MODE == 'final':
    if IN_COLAB:
        from google.colab import drive
        drive.mount('/content/drive')
        DRIVE_ROOT = '/content/drive/MyDrive/GAN_CCM_Paper2'
    else:
        DRIVE_ROOT = os.environ.get('P2_DRIVE_ROOT', '')
        assert DRIVE_ROOT, 'Final runs need persistent storage: run in Colab with Drive, or set P2_DRIVE_ROOT.'
    RUN_DIR = os.path.join(DRIVE_ROOT, 'final_multiseed', EXP_ID)
    ARCHIVE_DIR = os.path.join(DRIVE_ROOT, 'archives')
else:
    SMOKE_ROOT = os.environ.get('P2_SMOKE_ROOT', '/content/p2_smoke' if IN_COLAB else os.path.abspath('p2_smoke'))
    RUN_DIR = os.path.join(SMOKE_ROOT, EXP_ID)
    ARCHIVE_DIR = os.path.join(SMOKE_ROOT, 'archives')
    assert 'final_multiseed' not in RUN_DIR
DATA_DIR = '/content/medmnist_data' if IN_COLAB else os.path.abspath('medmnist_data')
SUB = {k: os.path.join(RUN_DIR, k) for k in ['config', 'checkpoints', 'histories', 'metrics', 'arrays', 'images',
                                               'sensitivity', 'classifier', 'timing', 'analysis', 'figures', 'tables', 'logs']}
for p in list(SUB.values()) + [ARCHIVE_DIR, DATA_DIR, os.path.join(SUB['metrics'], 'per_image'),
                               os.path.join(SUB['metrics'], 'per_pair'), os.path.join(SUB['config'], 'previous_results')]:
    os.makedirs(p, exist_ok=True)

def atomic_write_bytes(path, data):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
def atomic_json(path, obj):
    atomic_write_bytes(path, json.dumps(obj, indent=1, default=str).encode())
def atomic_csv(df, path):
    atomic_write_bytes(path, df.to_csv(index=False).encode())
def log(msg):
    line = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line)
    with open(os.path.join(SUB['logs'], 'run_log.txt'), 'a') as f:
        f.write(line + '\n')

cfg_path = os.path.join(SUB['config'], 'config.json')
if os.path.exists(cfg_path):
    old = json.load(open(cfg_path))
    assert old['fingerprint'] == FINGERPRINT, 'Existing folder has a different configuration fingerprint: refusing to continue.'
    log(f'Resuming existing experiment folder {RUN_DIR}')
else:
    atomic_json(cfg_path, dict(config=CFG, fingerprint=FINGERPRINT, exp_id=EXP_ID, notebook_version=NOTEBOOK_VERSION,
                               created=datetime.datetime.now().isoformat()))
    atomic_write_bytes(os.path.join(SUB['config'], 'fingerprint.txt'), FINGERPRINT.encode())
    log(f'Created experiment folder {RUN_DIR}')
print('RUN_DIR:', RUN_DIR)

# ======================================================================
# Notebook code cell 4 of 27 (execution count: 4)
# ======================================================================
PREVIOUS_SINGLE_SEED_CSV = """dataset,config,PSNR,SSIM,Entropy,Corr_H,Corr_V,Corr_D,NPCR,UACI,NPCR_pairs_u_changed_pct,enc_ms_per_img,dec_ms_per_img
breastmnist,M01,27.8406,0.8795,7.9278,-0.0059,0.0059,0.0226,1.6213,0.0066,100.0,0.4034,0.334
breastmnist,M02,27.8406,0.8795,7.9549,0.0002,-0.0019,-0.0017,70.1748,23.5803,100.0,0.3439,0.3661
breastmnist,M03,27.8406,0.8795,7.9278,-0.0153,-0.0162,0.0228,1.6213,0.0066,100.0,0.3259,0.3333
breastmnist,M04,27.8406,0.8795,7.9542,-0.001,-0.0011,-0.0008,99.569,33.4984,100.0,0.347,0.366
breastmnist,M05,inf,1.0,7.9539,0.0009,0.0017,-0.0002,99.5197,33.4764,100.0,0.04,0.0123
breastmnist,M06,30.2044,0.9165,7.954,-0.0001,0.0009,-0.0011,99.5576,33.4402,100.0,0.36,0.3592
breastmnist,M07,30.2044,0.9165,7.4808,-0.0264,-0.0708,-0.2698,0.3268,0.0013,100.0,0.3152,0.3269
breastmnist,REF,,,7.9549,-0.0026,-0.0016,-0.001,99.6094,33.4627,,,
pneumoniamnist,M01,27.2322,0.8144,6.1386,-0.4025,-0.3971,0.418,0.0714,0.0003,90.5,0.3288,0.3181
pneumoniamnist,M02,27.2322,0.8144,7.9547,-0.0,0.0001,0.0008,48.8406,16.3426,90.5,0.3441,0.4603
pneumoniamnist,M03,27.2322,0.8144,6.1386,-0.4038,-0.4118,0.4158,0.0714,0.0003,90.5,0.3231,0.3224
pneumoniamnist,M04,27.2322,0.8144,7.9545,-0.0008,-0.0001,-0.0002,90.0599,30.2781,90.5,0.3465,0.4585
pneumoniamnist,M05,inf,1.0,7.9544,-0.0008,-0.0007,-0.0004,99.4891,33.4751,100.0,0.0379,0.0114
pneumoniamnist,M06,27.5906,0.8191,7.9546,-0.0002,-0.0001,-0.0006,95.5593,32.1165,96.0,0.3499,0.4606
pneumoniamnist,M07,27.5906,0.8191,7.5567,-0.6078,-0.5198,0.472,0.1111,0.0004,96.0,0.3211,0.32
pneumoniamnist,REF,,,7.9547,-0.0009,-0.0007,-0.0002,99.6094,33.4627,,,
dermamnist,M01,24.5915,0.6676,7.1698,-0.0969,0.1893,0.053,0.057,0.0002,97.0,0.3713,0.3658
dermamnist,M02,24.5915,0.6676,7.9547,-0.0002,-0.0002,-0.0,59.3538,19.9086,97.0,0.4436,0.5037
dermamnist,M03,24.5915,0.6676,7.1698,-0.1065,0.0945,-0.0123,0.057,0.0002,97.0,0.3743,0.3732
dermamnist,M04,24.5915,0.6676,7.9545,-0.0002,-0.0004,-0.0005,96.5616,32.4614,97.0,0.4569,0.5222
dermamnist,M05,inf,1.0,7.9547,-0.0005,-0.0003,-0.0005,99.5486,33.4341,100.0,0.1213,0.0267
dermamnist,M06,23.7555,0.6455,7.9545,-0.0006,-0.0003,-0.0003,86.1067,28.9392,86.5,0.4607,0.5343
dermamnist,M07,23.7555,0.6455,6.3161,-0.009,-0.0442,-0.2847,0.0216,0.0001,86.5,0.3871,0.389
dermamnist,REF,,,7.9546,-0.0003,-0.0005,-0.0005,99.6094,33.4627,,,"""
prev_path = os.path.join(SUB['config'], 'previous_results', 'single_seed42_v2_3_cell37_TRANSCRIBED.csv')
if not os.path.exists(prev_path):
    atomic_write_bytes(prev_path, PREVIOUS_SINGLE_SEED_CSV.strip().encode())
    atomic_write_bytes(prev_path.replace('.csv', '_README.txt'),
        b'Transcribed from the printed output of GAN_Chaos_CCM_Medical_Encryption_v2 (3).ipynb, cell 37 (4 decimals). '
        b'Earlier single-seed (42) 50-epoch H4 run. Kept for documentation only; superseded by the multi-seed experiment.')
print(pd.read_csv(prev_path).head(3))

# ======================================================================
# Notebook code cell 5 of 27 (execution count: 5)
# ======================================================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP = CFG['use_amp'] and DEVICE.type == 'cuda'
if RUN_MODE == 'final':
    assert DEVICE.type == 'cuda', 'The final experiment needs a GPU (Runtime > Change runtime type > T4 GPU).'
ENV = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
           cudnn=torch.backends.cudnn.version(), medmnist=medmnist.__version__, numpy=np.__version__,
           scipy=scipy.__version__, sklearn=sklearn.__version__, pandas=pd.__version__,
           device=torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'cpu',
           gpu_memory_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if DEVICE.type == 'cuda' else None,
           amp=AMP, platform=platform.platform(), in_colab=IN_COLAB, notebook_version=NOTEBOOK_VERSION)
atomic_json(os.path.join(SUB['config'], f"environment_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"), ENV)
print(ENV)

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
# cuDNN back-propagation can still be non-deterministic on GPU; reruns may differ slightly. The chaotic stage is exact.

def get_rng_state(shuffle_gen):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                shuffle=shuffle_gen.get_state())
def _cpu_byte(t):
    # RNG states must be CPU ByteTensors; torch.load(map_location='cuda') moves them to the GPU, so move them back
    return t.detach().to('cpu', torch.uint8) if torch.is_tensor(t) else torch.as_tensor(t, dtype=torch.uint8)

def set_rng_state(st, shuffle_gen):
    random.setstate(st['python']); np.random.set_state(st['numpy']); torch.set_rng_state(_cpu_byte(st['torch']))
    if st['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([_cpu_byte(s) for s in st['cuda']])
    shuffle_gen.set_state(_cpu_byte(st['shuffle']))

# ======================================================================
# Notebook code cell 6 of 27 (execution count: 6)
# ======================================================================
def _make_synthetic_npz(flag, n=(48, 16, 24)):
    # SMOKE TEST ONLY: smooth random images with random labels in the MedMNIST file format.
    rng = np.random.default_rng(0)
    ch = INFO[flag]['n_channels']; ncls = len(INFO[flag]['label']); out = {}
    for split, k in zip(['train', 'val', 'test'], n):
        yy, xx = np.mgrid[0:64, 0:64] / 64
        imgs = []
        for _ in range(k):
            f = rng.uniform(1, 4, size=2); ph = rng.uniform(0, 6, size=2)
            base = 0.5 + 0.25*np.sin(2*np.pi*f[0]*xx + ph[0]) + 0.25*np.cos(2*np.pi*f[1]*yy + ph[1])
            img = np.clip(base[..., None] * rng.uniform(0.6, 1, size=ch) * 255, 0, 255).astype(np.uint8)
            imgs.append(img[..., 0] if ch == 1 else img)
        out[f'{split}_images'] = np.stack(imgs); out[f'{split}_labels'] = rng.integers(0, ncls, (k, 1)).astype(np.uint8)
    np.savez(os.path.join(DATA_DIR, f'{flag}_64.npz'), **out)

def load_dataset(flag):
    cls = getattr(medmnist, INFO[flag]['python_class'])
    if RUN_MODE == 'smoke' and not os.path.exists(os.path.join(DATA_DIR, f'{flag}_64.npz')):
        _make_synthetic_npz(flag)
    out = {}
    for split in ['train', 'val', 'test']:
        ds = cls(split=split, download=(RUN_MODE == 'final'), size=CFG['img_size'], root=DATA_DIR)
        arr = np.asarray(ds.imgs)
        arr = arr[:, None] if arr.ndim == 3 else arr.transpose(0, 3, 1, 2)
        out[split] = torch.from_numpy(np.ascontiguousarray(arr)).to(torch.uint8)
        out[split + '_labels'] = np.asarray(ds.labels).reshape(len(arr), -1)
    out['task'] = INFO[flag]['task']; out['n_classes'] = len(INFO[flag]['label']); out['label_names'] = INFO[flag]['label']
    return out

DATASETS = CFG['datasets']
DATA = {flag: load_dataset(flag) for flag in DATASETS}
rows = []
for flag, s in DATA.items():
    rows.append(dict(dataset=flag, channels=s['train'].shape[1], size=f"{s['train'].shape[2]}x{s['train'].shape[3]}",
                     train=len(s['train']), val=len(s['val']), test=len(s['test']), task=s['task'], n_classes=s['n_classes']))
DATA_SUMMARY = pd.DataFrame(rows); atomic_csv(DATA_SUMMARY, os.path.join(SUB['tables'], 'dataset_summary.csv'))
if RUN_MODE == 'final':
    expected = {'breastmnist': (546, 78, 156), 'pneumoniamnist': (4708, 524, 624), 'dermamnist': (7007, 1003, 2005)}
    for _, r in DATA_SUMMARY.iterrows():
        assert (r.train, r.val, r.test) == expected[r.dataset], f'Unexpected split sizes for {r.dataset}'
print(DATA_SUMMARY.to_string(index=False))

def show_uint8(ax, img, title=None):
    img = img.cpu().numpy() if torch.is_tensor(img) else np.asarray(img)
    if img.shape[0] == 1: ax.imshow(img[0], cmap='gray', vmin=0, vmax=255, interpolation='nearest')
    else: ax.imshow(img.transpose(1, 2, 0), interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    if title: ax.set_title(title, fontsize=7)

FIG_DIR, TAB_DIR = SUB['figures'], SUB['tables']
DNAME = {'breastmnist': 'BreastMNIST', 'pneumoniamnist': 'PneumoniaMNIST', 'dermamnist': 'DermaMNIST'}
def savefig(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name + '.png')); fig.savefig(os.path.join(FIG_DIR, name + '.svg')); plt.close(fig)

fig, axes = plt.subplots(len(DATASETS), 8, figsize=(7.2, 0.95 * len(DATASETS)))
axes = np.atleast_2d(axes)
for r, flag in enumerate(DATASETS):
    for c in range(8): show_uint8(axes[r, c], DATA[flag]['train'][c])
    axes[r, 0].set_ylabel(DNAME[flag], fontsize=7)
fig.suptitle('First eight training images of each dataset (64 × 64)', fontsize=8); savefig(fig, 'F01_dataset_samples')

# ======================================================================
# Notebook code cell 7 of 27 (execution count: 7)
# ======================================================================
def logistic_keystream(length, x0, mu, k_digits, transient):
    x = float(x0)
    for _ in range(transient):
        x = mu * x * (1.0 - x)
    out = np.empty(length, dtype=np.int64); scale = 10.0 ** k_digits
    for i in range(length):
        x = mu * x * (1.0 - x)
        out[i] = int(round(x * scale)) % 256
    return out

def prefix_xor(a):                      # inclusive prefix XOR along dim 1 (Hillis–Steele scan)
    s, L = 1, a.shape[1]
    while s < L:
        b = a.clone(); b[:, s:] = a[:, s:] ^ a[:, :-s]; a = b; s *= 2
    return a

def diffuse(u, phi, S):                 # u: B x L int64 in [0, 255]
    return prefix_xor(phi ^ ((u + phi) & 255)) ^ S

def undiffuse(c, phi, S):
    prev = torch.cat([torch.full_like(c[:, :1], S), c[:, :-1]], dim=1)
    return ((c ^ prev ^ phi) - phi) & 255

def diffuse_sequential(u_row, phi, S):  # reference definition (Chen et al., 2004), used only for verification
    out, prev = np.empty_like(u_row), S
    for k in range(len(u_row)):
        prev = phi[k] ^ ((u_row[k] + phi[k]) % 256) ^ prev; out[k] = prev
    return out

# ======================================================================
# Notebook code cell 8 of 27 (execution count: 8)
# ======================================================================
def cat_gather_index(N, a, b, iters):
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    ii, jj = ii.ravel(), jj.ravel(); src = ii * N + jj
    for _ in range(iters):
        ii, jj = (ii + a * jj) % N, (b * ii + (a * b + 1) * jj) % N
    gather = np.empty(N * N, dtype=np.int64); gather[ii * N + jj] = src
    return gather

def cat_period(N, a, b, max_iter=10000):
    g1 = cat_gather_index(N, a, b, 1); g = g1.copy(); ident = np.arange(N * N)
    for p in range(1, max_iter + 1):
        if np.array_equal(g, ident): return p
        g = g[g1]
    return None

# ======================================================================
# Notebook code cell 9 of 27 (execution count: 9)
# ======================================================================
class ChaosCipher:
    def __init__(self, channels, N, key, use_logistic=True, use_cat=True, device=None):
        device = device or DEVICE
        self.C, self.N, self.key = channels, N, key
        self.use_logistic, self.use_cat, self.R = use_logistic, use_cat, key['rounds']
        L = channels * N * N
        t0 = time.perf_counter()
        ks = logistic_keystream(self.R * L, key['x0'], key['mu'], key['k_digits'], key['transient'])
        self.keystream_time_s = time.perf_counter() - t0
        self.phi = [torch.from_numpy(ks[r*L:(r+1)*L]).to(device) for r in range(self.R)]
        g = cat_gather_index(N, key['cat_a'], key['cat_b'], key['cat_iters'])
        self.gather = torch.from_numpy(g).to(device); self.inv_gather = torch.from_numpy(np.argsort(g)).to(device)
        self.S = int(key['S'])
    def _flat(self, u):   return u.permute(0, 2, 3, 1).reshape(u.shape[0], -1)
    def _unflat(self, f): return f.reshape(f.shape[0], self.N, self.N, self.C).permute(0, 3, 1, 2)
    def diffuse_round(self, u, r):     return self._unflat(diffuse(self._flat(u), self.phi[r], self.S))
    def undiffuse_round(self, u, r):   return self._unflat(undiffuse(self._flat(u), self.phi[r], self.S))
    def permute(self, u):     return u.reshape(u.shape[0], self.C, -1)[:, :, self.gather].reshape(u.shape)
    def unpermute(self, u):   return u.reshape(u.shape[0], self.C, -1)[:, :, self.inv_gather].reshape(u.shape)
    @torch.no_grad()
    def encrypt(self, u8):
        u = u8.long()
        for r in range(self.R):
            if self.use_logistic: u = self.diffuse_round(u, r)
            if self.use_cat:      u = self.permute(u)
        return u.to(torch.uint8)
    @torch.no_grad()
    def decrypt(self, c8):
        u = c8.long()
        for r in reversed(range(self.R)):
            if self.use_cat:      u = self.unpermute(u)
            if self.use_logistic: u = self.undiffuse_round(u, r)
        return u.to(torch.uint8)
    @torch.no_grad()
    def trace(self, u8):
        fwd, inv = [], []
        u = u8.long()
        for r in range(self.R):
            u = self.diffuse_round(u, r); fwd.append((f'diffusion_r{r+1}', u.to(torch.uint8)))
            u = self.permute(u);          fwd.append((f'ccm_r{r+1}', u.to(torch.uint8)))
        for r in reversed(range(self.R)):
            u = self.unpermute(u);        inv.append((f'inv_ccm_r{r+1}', u.to(torch.uint8)))
            u = self.undiffuse_round(u, r); inv.append((f'inv_diffusion_r{r+1}', u.to(torch.uint8)))
        return fwd, inv

def test_chaos():
    g = torch.Generator().manual_seed(0); N = CFG['img_size']; K = CFG['chaos_key']
    L = 3 * N * N
    phi = torch.from_numpy(logistic_keystream(L, K['x0'], K['mu'], K['k_digits'], K['transient']))
    u = torch.randint(0, 256, (2, L), generator=g).long()
    vec = diffuse(u, phi, K['S'])
    seq = np.stack([diffuse_sequential(u[i].numpy(), phi.numpy(), K['S']) for i in range(2)])
    assert np.array_equal(vec.numpy(), seq), 'vectorised diffusion differs from the sequential definition'
    assert torch.equal(undiffuse(vec, phi, K['S']), u), 'inverse diffusion failed'
    gi = cat_gather_index(N, K['cat_a'], K['cat_b'], K['cat_iters'])
    assert np.array_equal(np.sort(gi), np.arange(N * N)), 'CCM is not a bijection'
    A = np.array([[1, K['cat_a']], [K['cat_b'], K['cat_a'] * K['cat_b'] + 1]])
    Ainv = np.array([[K['cat_a'] * K['cat_b'] + 1, -K['cat_a']], [-K['cat_b'], 1]])
    assert round(np.linalg.det(A)) == 1 and np.array_equal((A @ Ainv) % N, np.eye(2, dtype=int)), 'A^-1 wrong'
    P = cat_period(N, K['cat_a'], K['cat_b'])
    assert K['cat_iters'] % P != 0 and (K['cat_iters'] * K['rounds']) % P != 0, 'CCM iterations reduce to the identity'
    for ch in (1, 3):
        x = torch.randint(0, 256, (4, ch, N, N), generator=g, dtype=torch.uint8).to(DEVICE)
        for lg, ct in [(True, True), (True, False), (False, True)]:
            cc = ChaosCipher(ch, N, K, lg, ct); c = cc.encrypt(x)
            assert c.dtype == torch.uint8 and c.shape == x.shape and torch.equal(cc.decrypt(c), x), f'round trip failed ch={ch}'
        cc = ChaosCipher(ch, N, K); fwd, inv = cc.trace(x)
        assert torch.equal(fwd[-1][1], cc.encrypt(x)) and torch.equal(inv[-1][1], x), 'trace inconsistent'
        hist0 = torch.stack([torch.bincount(x[i, c].flatten().long(), minlength=256) for i in range(4) for c in range(ch)])
        p = cc.permute(x.long())
        hist1 = torch.stack([torch.bincount(p[i, c].flatten(), minlength=256) for i in range(4) for c in range(ch)])
        assert torch.equal(hist0, hist1), 'CCM changed a histogram'
    cc = ChaosCipher(1, N, K); bad = dict(K, x0=K['x0'] + CFG['sensitivity']['key_delta_x0'])
    x = torch.randint(0, 256, (1, 1, N, N), generator=g, dtype=torch.uint8).to(DEVICE)
    frac = (ChaosCipher(1, N, bad).decrypt(cc.encrypt(x)) != x).float().mean().item()
    print(f'CCM period P({N}) = {P}; iterations per round {K["cat_iters"]}; wrong-key (x0 + 1e-10) decryption: {100*frac:.2f} % pixels wrong')
    print('All chaotic-stage tests passed (exact inversion for grayscale and RGB, histogram preservation of CCM).')
    return P
CAT_PERIOD = test_chaos()

# ======================================================================
# Notebook code cell 10 of 27 (execution count: 10)
# ======================================================================
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(ch, ch, 3, 1, 1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(True),
                                  nn.Conv2d(ch, ch, 3, 1, 1, bias=False), nn.BatchNorm2d(ch))
    def forward(self, x): return x + self.body(x)

class Generator(nn.Module):
    def __init__(self, ch, base=None, n_res=None):
        super().__init__()
        b = base or CFG['base_ch']; n_res = n_res or CFG['n_res']
        layers = [nn.Conv2d(ch, b, 7, 1, 3, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                  nn.Conv2d(b, 2*b, 3, 2, 1, bias=False), nn.BatchNorm2d(2*b), nn.ReLU(True),
                  nn.Conv2d(2*b, 4*b, 3, 2, 1, bias=False), nn.BatchNorm2d(4*b), nn.ReLU(True)]
        layers += [ResBlock(4*b) for _ in range(n_res)]
        layers += [nn.ConvTranspose2d(4*b, 2*b, 3, 2, 1, output_padding=1, bias=False), nn.BatchNorm2d(2*b), nn.ReLU(True),
                   nn.ConvTranspose2d(2*b, b, 3, 2, 1, output_padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                   nn.Conv2d(b, ch, 7, 1, 3), nn.Tanh()]
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

class Discriminator(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, 32, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(32, 64, 4, 2, 1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True),
            nn.Conv2d(128, 1, 4, 1, 1))
    def forward(self, x): return self.net(x)

def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None: nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02); nn.init.zeros_(m.bias)

def n_params(m): return sum(p.numel() for p in m.parameters())

def layer_table(model, in_shape):
    rows, x = [], torch.zeros(1, *in_shape)
    mods = list(model.net)
    for i, m in enumerate(mods):
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, ResBlock)):
            y = m(x); nxt = [type(n).__name__ for n in mods[i+1:i+3]]
            act = next((n for n in nxt if n in ('ReLU', 'LeakyReLU', 'Tanh')), 'none (residual sum)' if isinstance(m, ResBlock) else 'none (logits)')
            if isinstance(m, ResBlock): k, s, p, name = '3x3 (x2)', '1', '1', 'Residual block'
            else: k, s, p, name = f'{m.kernel_size[0]}x{m.kernel_size[1]}', str(m.stride[0]), str(m.padding[0]), type(m).__name__
            bn = mods[i+1] if i + 1 < len(mods) and isinstance(mods[i+1], nn.BatchNorm2d) else None
            rows.append(dict(layer=name, kernel=k, stride=s, padding=p, normalisation='BatchNorm' if (bn is not None or isinstance(m, ResBlock)) else '-',
                             activation=act, input=' x '.join(map(str, x.shape[1:])), output=' x '.join(map(str, y.shape[1:])),
                             conv_params=n_params(m), bn_params=n_params(bn) if bn is not None else 0))
            x = y
        else:
            x = m(x)
    return pd.DataFrame(rows)

with torch.no_grad():
    for ch, tag in ((1, 'gray'), (3, 'rgb')):
        gt = layer_table(Generator(ch).eval(), (ch, 64, 64)); dt = layer_table(Discriminator(ch).eval(), (ch, 64, 64))
        atomic_csv(gt, os.path.join(TAB_DIR, f'T_generator_architecture_{tag}.csv')); atomic_csv(dt, os.path.join(TAB_DIR, f'T_discriminator_architecture_{tag}.csv'))
        y = Generator(ch)(torch.zeros(2, ch, 64, 64)); d = Discriminator(ch)(torch.zeros(2, ch, 64, 64))
        assert y.shape == (2, ch, 64, 64) and d.shape == (2, 1, 7, 7), 'unexpected tensor shape'
PARAMS = pd.DataFrame([dict(channels=ch, G_E=n_params(Generator(ch)), G_D=n_params(Generator(ch)), D=n_params(Discriminator(ch))) for ch in (1, 3)])
PARAMS['G_E_plus_G_D'] = PARAMS.G_E + PARAMS.G_D; PARAMS['training_total'] = PARAMS.G_E_plus_G_D + PARAMS.D
assert PARAMS.G_E.tolist() == [778945, 785219] and PARAMS.D.tolist() == [166817, 167841], 'parameter counts differ from the approved architecture'
atomic_csv(PARAMS, os.path.join(TAB_DIR, 'T_parameter_counts.csv'))
print(PARAMS.to_string(index=False)); print(gt.to_string(index=False))

# ======================================================================
# Notebook code cell 11 of 27 (execution count: 11)
# ======================================================================
def to_uint8(y):   return torch.round((y.float().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8)
def from_uint8(u): return u.float() / 127.5 - 1.0
def quantize_ste(y):
    q = torch.round((y + 1.0) * 127.5) / 127.5 - 1.0
    return y + (q - y).detach()
_y = torch.rand(2, 1, 8, 8) * 2 - 1
assert torch.allclose(quantize_ste(_y), from_uint8(to_uint8(_y)), atol=1e-6)
_y.requires_grad_(True); quantize_ste(_y).sum().backward()
assert torch.allclose(_y.grad, torch.ones_like(_y)), 'STE gradient is not the identity'
_q = to_uint8(torch.linspace(-1, 1, 100001)); assert _q.min() == 0 and _q.max() == 255 and len(torch.unique(_q)) == 256
print('Quantiser tests passed.')

# ======================================================================
# Notebook code cell 12 of 27 (execution count: 12)
# ======================================================================
def _gauss_window(size=11, sigma=1.5, device='cpu'):
    g = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    g = torch.exp(-g**2 / (2 * sigma**2)); g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None]

def ssim_map_mean(x, y, data_range):     # per-image SSIM (mean over valid pixels and channels)
    C = x.shape[1]; w = _gauss_window(device=x.device).expand(C, 1, 11, 11)
    C1, C2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_x, mu_y = F.conv2d(x, w, groups=C), F.conv2d(y, w, groups=C)
    sxx = F.conv2d(x * x, w, groups=C) - mu_x**2; syy = F.conv2d(y * y, w, groups=C) - mu_y**2
    sxy = F.conv2d(x * y, w, groups=C) - mu_x * mu_y
    s = ((2*mu_x*mu_y + C1) * (2*sxy + C2)) / ((mu_x**2 + mu_y**2 + C1) * (sxx + syy + C2))
    return s.mean(dim=(1, 2, 3))

bce = nn.BCEWithLogitsLoss()
def loss_D(D, real_c, fake_c):
    pr, pf = D(real_c), D(fake_c)
    return 0.5 * (bce(pr, torch.ones_like(pr)) + bce(pf, torch.zeros_like(pf))), pr.detach(), pf.detach()
def loss_G(D, d_in, x, x_hat, lam_adv, lam_rec, lam_ssim):
    pf = D(d_in) if lam_adv > 0 else None
    l_adv = bce(pf, torch.ones_like(pf)) if lam_adv > 0 else torch.zeros((), device=x.device)
    l_rec = (x_hat.float() - x).abs().mean()
    l_ssim = 1.0 - ssim_map_mean((x_hat.float() + 1) / 2, (x + 1) / 2, 1.0).mean()
    return lam_adv * l_adv + lam_rec * l_rec + lam_ssim * l_ssim, l_adv.detach(), l_rec.detach(), l_ssim.detach()

def psnr_uint8(a, b):
    mse = ((a.float() - b.float()) ** 2).mean(dim=(1, 2, 3))
    return torch.where(mse == 0, torch.full_like(mse, float('inf')), 10 * torch.log10(255.0**2 / mse))

def entropy_uint8(c8):                   # B x C x H x W -> per-image entropy, mean over channels (256-bin histograms)
    B, C = c8.shape[:2]; flat = c8.reshape(B * C, -1).long()
    h = torch.zeros(B * C, 256, dtype=torch.float64).scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.float64))
    p = h / h.sum(1, keepdim=True)
    e = -(torch.where(p > 0, p * torch.log2(p), torch.zeros_like(p))).sum(1)
    return e.reshape(B, C).mean(1).float()

def _pearson_rows(a, b):                 # a, b: M x K -> Pearson r per row (nan if constant)
    a = a - a.mean(1, keepdim=True); b = b - b.mean(1, keepdim=True)
    den = torch.sqrt((a * a).sum(1) * (b * b).sum(1))
    return torch.where(den > 0, (a * b).sum(1) / den, torch.full_like(den, float('nan')))

def adjacent_corr(x8):                   # -> B x 3 (H, V, D): Pearson over all adjacent pairs, nan-mean over channels
    x = x8.double(); B, C = x.shape[:2]; out = []
    for p, q in ((x[..., :, :-1], x[..., :, 1:]), (x[..., :-1, :], x[..., 1:, :]), (x[..., :-1, :-1], x[..., 1:, 1:])):
        r = _pearson_rows(p.reshape(B * C, -1), q.reshape(B * C, -1)).reshape(B, C)
        out.append(torch.nanmean(r, dim=1))
    return torch.stack(out, 1).float().numpy()

def _check_metrics():
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, 256, (3, 3, 64, 64), generator=g, dtype=torch.uint8); x[1] = 7    # constant image -> nan correlation
    ref_e, ref_c = [], []
    for i in range(3):
        e, cs = [], []
        for c in range(3):
            p = torch.bincount(x[i, c].flatten().long(), minlength=256).double(); p = p / p.sum(); p = p[p > 0]
            e.append(float(-(p * torch.log2(p)).sum()))
            im = x[i, c].double()
            def pr(a, b):
                a, b = a.flatten() - a.mean(), b.flatten() - b.mean(); d = torch.sqrt((a*a).sum() * (b*b).sum())
                return float((a*b).sum() / d) if d > 0 else float('nan')
            cs.append([pr(im[:, :-1], im[:, 1:]), pr(im[:-1, :], im[1:, :]), pr(im[:-1, :-1], im[1:, 1:])])
        ref_e.append(np.mean(e)); ref_c.append(np.nanmean(np.array(cs), 0) if not np.all(np.isnan(cs)) else [np.nan]*3)
    assert np.allclose(entropy_uint8(x).numpy(), ref_e, atol=1e-5)
    got = adjacent_corr(x); assert np.allclose(got[[0, 2]], np.array(ref_c)[[0, 2]], atol=1e-5) and np.all(np.isnan(got[1]))
    try:
        from skimage.metrics import structural_similarity as sk_ssim
        a = np.random.default_rng(1).integers(0, 256, (64, 64)).astype(np.float64)
        b = np.clip(a + np.random.default_rng(2).normal(0, 20, a.shape), 0, 255)
        ours = ssim_map_mean(torch.tensor(a)[None, None].float(), torch.tensor(b)[None, None].float(), 255.0).item()
        ref = sk_ssim(a, b, data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
        assert abs(ours - ref) < 1e-3; print(f'SSIM check: ours {ours:.6f} | scikit-image {ref:.6f}')
    except ImportError:
        print('scikit-image not available: SSIM cross-check skipped')
    a = torch.randint(0, 256, (2, 1, 64, 64), generator=g, dtype=torch.uint8)
    assert torch.isinf(psnr_uint8(a, a)).all()
    print('Metric implementations verified (entropy, correlation incl. constant image, SSIM, PSNR = inf for exact images).')
_check_metrics()

# ======================================================================
# Notebook code cell 13 of 27 (execution count: 13)
# ======================================================================
def safe_torch_save(obj, path, keep_prev=False):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        torch.save(obj, f); f.flush(); os.fsync(f.fileno())
    if keep_prev and os.path.exists(path):
        os.replace(path, path.replace('.pt', '_prev.pt'))
    os.replace(tmp, path)

def try_load(path):
    try:
        return torch.load(path, map_location=DEVICE, weights_only=False)
    except Exception as e:
        log(f'WARNING: could not read {path}: {type(e).__name__}: {e}')
        return None

def run_dir(flag, seed, tag): return os.path.join(SUB['checkpoints'], flag, f'seed{seed}', tag)

def compat_record(flag, seed, tag, hp, ch):
    return dict(fingerprint=FINGERPRINT, flag=flag, seed=seed, tag=tag, epochs=CFG['epochs'],
                hp={k: hp[k] for k in ('lam_adv', 'lam_rec', 'lam_ssim', 'warmup_frac')},
                params=dict(G=n_params(Generator(ch)), D=n_params(Discriminator(ch))), notebook_version=NOTEBOOK_VERSION)

# ======================================================================
# Notebook code cell 14 of 27 (execution count: 14)
# ======================================================================
def batches(t, bs, shuffle, gen=None):
    idx = torch.randperm(len(t), generator=gen) if shuffle else torch.arange(len(t))
    for i in range(0, len(t), bs):
        yield t[idx[i:i+bs]]

@torch.no_grad()
def gan_roundtrip_uint8(G_E, G_D, x8, bs=256):
    outs, us = [], []
    for xb in batches(x8, bs, False):
        u = to_uint8(G_E(from_uint8(xb.to(DEVICE)))); outs.append(to_uint8(G_D(from_uint8(u))).cpu()); us.append(u.cpu())
    return torch.cat(outs), torch.cat(us)

def _mean_finite(p): return p[torch.isfinite(p)].mean().item() if torch.isfinite(p).any() else float('inf')

@torch.no_grad()
def recalibrate_bn(G_E, G_D, x8, n=None, bs=64):
    n = n or CFG['bn_recal_images']
    bns = [m for M in (G_E, G_D) for m in M.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in bns: m.reset_running_stats(); m.momentum = None
    G_E.train(); G_D.train()
    idx = torch.randperm(len(x8), generator=torch.Generator().manual_seed(0))[:n]
    for xb in batches(x8[idx], bs, False):
        G_D(from_uint8(to_uint8(G_E(from_uint8(xb.to(DEVICE))))))
    for m in bns: m.momentum = 0.1
    G_E.eval(); G_D.eval()

@torch.no_grad()
def validate(G_E, G_D, x8):
    G_E.eval(); G_D.eval(); xh, _ = gan_roundtrip_uint8(G_E, G_D, x8); G_E.train(); G_D.train()
    return _mean_finite(psnr_uint8(x8, xh)), ssim_map_mean(x8.float(), xh.float(), 255.0).mean().item()

def grad_norm(params):
    g = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return float(torch.norm(torch.stack(g))) if g else 0.0

def train_gan(flag, seed, tag, hp):
    epochs = CFG['epochs']; warm = int(round(hp['warmup_frac'] * epochs))
    ch = DATA[flag]['train'].shape[1]; d = run_dir(flag, seed, tag); os.makedirs(d, exist_ok=True)
    last_p, best_p, done_p = os.path.join(d, 'last.pt'), os.path.join(d, 'best_weights.pt'), os.path.join(d, 'COMPLETE.json')
    compat = compat_record(flag, seed, tag, hp, ch)
    if os.path.exists(done_p):
        info = json.load(open(done_p)); assert info['compat'] == compat, f'{done_p}: incompatible finished run'
        log(f'[{flag}/seed{seed}/{tag}] already complete ({info["epochs_completed"]} epochs, best epoch {info["best_epoch"]}) - skipped')
        return
    seed_everything(seed)
    G_E, G_D, D = Generator(ch).to(DEVICE), Generator(ch).to(DEVICE), Discriminator(ch).to(DEVICE)
    for m in (G_E, G_D, D): m.apply(init_weights)
    opt_G = torch.optim.Adam(list(G_E.parameters()) + list(G_D.parameters()), lr=CFG['lr'], betas=tuple(CFG['betas']))
    opt_D = torch.optim.Adam(D.parameters(), lr=CFG['lr'], betas=tuple(CFG['betas']))
    sc_G, sc_D = torch.amp.GradScaler('cuda', enabled=AMP), torch.amp.GradScaler('cuda', enabled=AMP)
    gen = torch.Generator().manual_seed(seed)
    hist, start, best = [], 1, -1.0
    ck = None
    for cand in (last_p, last_p.replace('.pt', '_prev.pt')):
        if os.path.exists(cand):
            ck = try_load(cand)
            if ck is not None: break
    if ck is not None:
        if ck.get('compat') != compat:
            raise RuntimeError(f'Checkpoint {last_p} is incompatible with this configuration; it will not be resumed. '
                               f'Move it away only if you intend to retrain this run.')
        for m, k in ((G_E, 'G_E'), (G_D, 'G_D'), (D, 'D')): m.load_state_dict(ck[k])
        opt_G.load_state_dict(ck['opt_G']); opt_D.load_state_dict(ck['opt_D'])
        sc_G.load_state_dict(ck['sc_G']); sc_D.load_state_dict(ck['sc_D'])
        hist, start, best = ck['history'], ck['epoch'] + 1, ck['best_val_psnr']
        set_rng_state(ck['rng'], gen)
        log(f'[{flag}/seed{seed}/{tag}] resumed after epoch {ck["epoch"]}')
    train8, val8 = DATA[flag]['train'], DATA[flag]['val']
    for ep in range(start, epochs + 1):
        lam_adv = hp['lam_adv'] if ep > warm else 0.0
        if DEVICE.type == 'cuda': torch.cuda.synchronize()
        t0 = time.time()
        agg = dict(L_D=0., L_G=0., L_adv=0., L_rec=0., L_ssim=0., D_real_prob=0., D_fake_prob=0., D_acc=0.,
                   gradnorm_GE=0., gradnorm_GD=0., gradnorm_D=0.)
        nb = 0
        for xb in batches(train8, CFG['batch_size'], True, gen):
            x = from_uint8(xb.to(DEVICE, non_blocking=True))
            with torch.autocast('cuda', dtype=torch.float16, enabled=AMP):
                y = G_E(x)
                yq = quantize_ste(y.float()) if CFG['use_ste'] else y
                x_hat = G_D(yq)
            d_in = yq if CFG['d_on_quantized'] else y
            if lam_adv > 0:
                with torch.autocast('cuda', dtype=torch.float16, enabled=AMP):
                    lD, pr, pf = loss_D(D, torch.randint(0, 256, y.shape, device=DEVICE).float() / 127.5 - 1.0, d_in.detach())
                opt_D.zero_grad(set_to_none=True); sc_D.scale(lD).backward(); sc_D.unscale_(opt_D)
                gD = grad_norm(D.parameters()); sc_D.step(opt_D); sc_D.update()
                prr, pff = torch.sigmoid(pr.float()), torch.sigmoid(pf.float())
                agg['D_real_prob'] += float(prr.mean()); agg['D_fake_prob'] += float(pff.mean())
                agg['D_acc'] += float(0.5 * ((pr > 0).float().mean() + (pf < 0).float().mean())); agg['gradnorm_D'] += gD
            else:
                lD = torch.zeros((), device=DEVICE)
            with torch.autocast('cuda', dtype=torch.float16, enabled=AMP):
                lG, la, lr_, ls = loss_G(D, d_in, x, x_hat, lam_adv, hp['lam_rec'], hp['lam_ssim'])
            opt_G.zero_grad(set_to_none=True); sc_G.scale(lG).backward(); sc_G.unscale_(opt_G)
            agg['gradnorm_GE'] += grad_norm(G_E.parameters()); agg['gradnorm_GD'] += grad_norm(G_D.parameters())
            sc_G.step(opt_G); sc_G.update()
            for k, v in zip(('L_D', 'L_G', 'L_adv', 'L_rec', 'L_ssim'), (lD, lG, la, lr_, ls)): agg[k] += float(v.detach())
            nb += 1
        if DEVICE.type == 'cuda': torch.cuda.synchronize()
        ep_time = time.time() - t0
        if CFG['bn_recalibrate']: recalibrate_bn(G_E, G_D, train8)
        vp, vs = validate(G_E, G_D, val8)
        row = {k: v / nb for k, v in agg.items()}
        if lam_adv == 0:
            for k in ('D_real_prob', 'D_fake_prob', 'D_acc', 'gradnorm_D'): row[k] = float('nan')
        row.update(epoch=ep, lam_adv_active=lam_adv, val_psnr=vp, val_ssim=vs, epoch_time_s=ep_time, n_iters=nb)
        hist.append(row)
        print(f'[{flag}/seed{seed}/{tag}] ep {ep:3d}/{epochs} | L_D {row["L_D"]:.4f} L_adv {row["L_adv"]:.3f} '
              f'L_rec {row["L_rec"]:.4f} L_ssim {row["L_ssim"]:.4f} | D(real) {row["D_real_prob"]:.3f} D(fake) {row["D_fake_prob"]:.3f} '
              f'| val PSNR {vp:.2f} SSIM {vs:.4f} | {ep_time:.1f} s')
        if vp > best:
            best = vp
            safe_torch_save(dict(G_E=G_E.state_dict(), G_D=G_D.state_dict(), D=D.state_dict(), epoch=ep, val_psnr=vp,
                                 val_ssim=vs, compat=compat, chaos_key=CFG['chaos_key']), best_p)
        safe_torch_save(dict(G_E=G_E.state_dict(), G_D=G_D.state_dict(), D=D.state_dict(), opt_G=opt_G.state_dict(),
                             opt_D=opt_D.state_dict(), sc_G=sc_G.state_dict(), sc_D=sc_D.state_dict(), epoch=ep,
                             history=hist, best_val_psnr=best, compat=compat, rng=get_rng_state(gen)), last_p, keep_prev=True)
        _int_ep = int(os.environ.get('P2_TEST_INTERRUPT_EPOCH', '0'))       # smoke-test hook only (ignored in final mode)
        _flag_p = os.path.join(RUN_DIR, '.simulated_interrupt_done')
        if RUN_MODE == 'smoke' and ep == _int_ep and not os.path.exists(_flag_p):
            open(_flag_p, 'w').close(); raise KeyboardInterrupt('simulated interruption (smoke test of resume)')
    H = pd.DataFrame(hist); assert len(H) == epochs and H.epoch.tolist() == list(range(1, epochs + 1)), 'incomplete history'
    atomic_csv(H.assign(dataset=flag, seed=seed, model=tag), os.path.join(SUB['histories'], f'{flag}_seed{seed}_{tag}.csv'))
    bw = try_load(best_p)
    atomic_json(done_p, dict(compat=compat, epochs_completed=len(H), best_epoch=int(bw['epoch']), best_val_psnr=float(bw['val_psnr']),
                             train_time_s=float(H.epoch_time_s.sum()), finished=datetime.datetime.now().isoformat()))
    log(f'[{flag}/seed{seed}/{tag}] COMPLETE: {len(H)} epochs, best epoch {bw["epoch"]} (val PSNR {bw["val_psnr"]:.3f} dB)')

# ======================================================================
# Notebook code cell 15 of 27 (execution count: 15)
# ======================================================================
SEL_HP = dict(lam_adv=CFG['lam_adv'], lam_rec=CFG['lam_rec'], lam_ssim=CFG['lam_ssim'], warmup_frac=CFG['adv_warmup_frac'])
NOADV_HP = dict(SEL_HP, lam_adv=0.0, warmup_frac=0.0)
TRAIN_TAGS = {'gan': SEL_HP, 'gan_noadv': NOADV_HP}
t_all = time.time()
for seed in CFG['seeds']:
    for flag in DATASETS:
        for tag, hp in TRAIN_TAGS.items():
            train_gan(flag, seed, tag, hp)
            if DEVICE.type == 'cuda': torch.cuda.empty_cache()
log(f'Training stage finished in {(time.time() - t_all)/60:.1f} min (this session)')

# ======================================================================
# Notebook code cell 16 of 27 (execution count: 16)
# ======================================================================
# Training completeness check (must pass before evaluation)
rows = []
for seed in CFG['seeds']:
    for flag in DATASETS:
        for tag in TRAIN_TAGS:
            info = json.load(open(os.path.join(run_dir(flag, seed, tag), 'COMPLETE.json')))
            h = pd.read_csv(os.path.join(SUB['histories'], f'{flag}_seed{seed}_{tag}.csv'))
            assert info['epochs_completed'] == CFG['epochs'] == len(h), f'{flag}/{seed}/{tag}: not {CFG["epochs"]} epochs'
            rows.append(dict(dataset=flag, seed=seed, model=tag, epochs=len(h), best_epoch=info['best_epoch'],
                             best_val_psnr=info['best_val_psnr'], val_ssim_at_best=float(h.loc[h.epoch == info['best_epoch'], 'val_ssim'].iloc[0]),
                             adversarial_epochs_before_best=max(0, info['best_epoch'] - (WARMUP_EPOCHS if tag == 'gan' else info['best_epoch'])),
                             train_time_s=info['train_time_s'], mean_epoch_time_s=h.epoch_time_s.mean()))
TRAIN_SUMMARY = pd.DataFrame(rows); atomic_csv(TRAIN_SUMMARY, os.path.join(TAB_DIR, 'T_training_summary.csv'))
print(TRAIN_SUMMARY.round(3).to_string(index=False))

def load_models(flag, seed, tag):
    ch = DATA[flag]['train'].shape[1]; ck = try_load(os.path.join(run_dir(flag, seed, tag), 'best_weights.pt'))
    assert ck is not None and ck['compat'] == compat_record(flag, seed, tag, TRAIN_TAGS[tag], ch)
    G_E, G_D = Generator(ch).to(DEVICE), Generator(ch).to(DEVICE)
    G_E.load_state_dict(ck['G_E']); G_D.load_state_dict(ck['G_D']); G_E.eval(); G_D.eval()
    return G_E, G_D, int(ck['epoch'])

# ======================================================================
# Notebook code cell 17 of 27 (execution count: 17)
# ======================================================================
class Pipeline:
    def __init__(self, name, ch, G_E=None, G_D=None, use_logistic=False, use_cat=False):
        self.name, self.G_E, self.G_D = name, G_E, G_D
        self.chaos = ChaosCipher(ch, CFG['img_size'], CFG['chaos_key'], use_logistic, use_cat) if (use_logistic or use_cat) else None
    @torch.no_grad()
    def intermediate(self, x8): return to_uint8(self.G_E(from_uint8(x8))) if self.G_E is not None else x8
    @torch.no_grad()
    def encrypt(self, x8):
        u = self.intermediate(x8); return self.chaos.encrypt(u) if self.chaos is not None else u
    @torch.no_grad()
    def decrypt(self, c8):
        u = self.chaos.decrypt(c8) if self.chaos is not None else c8
        return to_uint8(self.G_D(from_uint8(u))) if self.G_D is not None else u

def build_pipelines(flag, seed):
    ch = DATA[flag]['train'].shape[1]; P = {}
    if seed is None:
        P['M05'] = Pipeline('M05 Logistic + CCM (no GAN)', ch, None, None, True, True); return P, {}
    gE, gD, be = load_models(flag, seed, 'gan'); nE, nD, bn = load_models(flag, seed, 'gan_noadv')
    P['M01'] = Pipeline('M01 GAN only', ch, gE, gD); P['M02'] = Pipeline('M02 GAN + Logistic', ch, gE, gD, True, False)
    P['M03'] = Pipeline('M03 GAN + CCM', ch, gE, gD, False, True); P['M04'] = Pipeline('M04 GAN + Logistic + CCM (proposed)', ch, gE, gD, True, True)
    P['M06'] = Pipeline('M06 proposed without adversarial loss', ch, nE, nD, True, True); P['M07'] = Pipeline('M07 GAN only without adversarial loss', ch, nE, nD)
    return P, dict(gan=be, gan_noadv=bn)

def make_pairs(x8, n_pairs, seed):
    rng = np.random.default_rng(seed); n = min(n_pairs, len(x8))
    idx = rng.choice(len(x8), n, replace=False)
    x1 = x8[idx].clone(); x2 = x1.clone(); C, H, W = x1.shape[1:]; info = []
    for k in range(n):
        c, i, j = int(rng.integers(C)), int(rng.integers(H)), int(rng.integers(W))
        v = int(x2[k, c, i, j]); x2[k, c, i, j] = v + 1 if v < 255 else v - 1
        info.append(dict(pair=k, test_index=int(idx[k]), channel=c, row=i, col=j, old=v, new=int(x2[k, c, i, j])))
    return x1, x2, pd.DataFrame(info)

@torch.no_grad()
def run_batched(fn, x8, bs=256):
    return torch.cat([fn(xb.to(DEVICE)).cpu() for xb in batches(x8, bs, False)])

def per_image_metrics(x8, C8, XH, U8=None):
    ps = psnr_uint8(x8, XH).numpy(); ss = ssim_map_mean(x8.float(), XH.float(), 255.0).numpy()
    ent = entropy_uint8(C8).numpy(); cc = adjacent_corr(C8)
    mae = (x8.float() - XH.float()).abs().mean(dim=(1, 2, 3)).numpy(); bias = (XH.float() - x8.float()).mean(dim=(1, 2, 3)).numpy()
    d = dict(test_index=np.arange(len(x8)), PSNR=ps, SSIM=ss, MAE=mae, mean_signed_error=bias, Entropy=ent,
             Corr_H=cc[:, 0], Corr_V=cc[:, 1], Corr_D=cc[:, 2], mean_intensity=x8.float().mean(dim=(1, 2, 3)).numpy())
    if U8 is not None: d['Entropy_u'] = entropy_uint8(U8).numpy()
    return pd.DataFrame(d)

def evaluate_seed(flag, seed):
    """Evaluate all configurations of one (dataset, seed); seed=None evaluates M05. Results are cached on Drive."""
    tag = f'seed{seed}' if seed is not None else 'seedNA'
    summ_p = os.path.join(SUB['metrics'], f'summary_{flag}_{tag}.csv')
    if os.path.exists(summ_p): return pd.read_csv(summ_p, dtype={'seed': str}, keep_default_na=False, na_values=[''])
    test8 = DATA[flag]['test']; pipes, best_ep = build_pipelines(flag, seed)
    x1, x2, pinfo = make_pairs(test8, CFG['n_npcr_pairs'], CFG['npcr_pair_seed'])
    corr_orig = adjacent_corr(test8); rows = []
    for key, pipe in pipes.items():
        C8 = run_batched(pipe.encrypt, test8); XH = run_batched(pipe.decrypt, C8)
        U8 = run_batched(pipe.intermediate, test8) if pipe.G_E is not None else None
        pim = per_image_metrics(test8, C8, XH, U8); atomic_csv(pim, os.path.join(SUB['metrics'], 'per_image', f'{flag}_{tag}_{key}.csv'))
        c1, c2 = run_batched(pipe.encrypt, x1), run_batched(pipe.encrypt, x2)
        u1, u2 = run_batched(pipe.intermediate, x1), run_batched(pipe.intermediate, x2)
        pp = pinfo.copy()
        pp['NPCR'] = ((c1 != c2).float().mean(dim=(1, 2, 3)) * 100).numpy()
        pp['UACI'] = (((c1.float() - c2.float()).abs() / 255.0).mean(dim=(1, 2, 3)) * 100).numpy()
        pp['u_changed'] = (u1 != u2).flatten(1).any(dim=1).numpy(); pp['u_n_changed'] = (u1 != u2).flatten(1).sum(1).numpy()
        atomic_csv(pp, os.path.join(SUB['metrics'], 'per_pair', f'{flag}_{tag}_{key}.csv'))
        fin = np.isfinite(pim.PSNR.values)
        rows.append(dict(dataset=flag, seed=seed if seed is not None else 'NA', config=key, name=pipe.name,
                         best_epoch=best_ep.get('gan_noadv' if key in ('M06', 'M07') else 'gan', np.nan),
                         PSNR=float(pim.PSNR[fin].mean()) if fin.any() else float('inf'), PSNR_sd_images=float(pim.PSNR[fin].std(ddof=1)) if fin.sum() > 1 else 0.0,
                         exact_reconstruction_pct=float((~fin).mean() * 100), SSIM=float(pim.SSIM.mean()), SSIM_sd_images=float(pim.SSIM.std(ddof=1)),
                         MAE=float(pim.MAE.mean()), Entropy=float(pim.Entropy.mean()), Corr_H=float(np.nanmean(pim.Corr_H)),
                         Corr_V=float(np.nanmean(pim.Corr_V)), Corr_D=float(np.nanmean(pim.Corr_D)),
                         Corr_H_orig=float(np.nanmean(corr_orig[:, 0])), Corr_V_orig=float(np.nanmean(corr_orig[:, 1])), Corr_D_orig=float(np.nanmean(corr_orig[:, 2])),
                         NPCR=float(pp.NPCR.mean()), NPCR_sd_pairs=float(pp.NPCR.std(ddof=1)), UACI=float(pp.UACI.mean()), UACI_sd_pairs=float(pp.UACI.std(ddof=1)),
                         u_changed_pct=float(pp.u_changed.mean() * 100), Entropy_u=float(pim.Entropy_u.mean()) if 'Entropy_u' in pim else np.nan))
        # arrays: reconstructions of M04/M05/M06 (for classifier and error analysis), stored images of M04/M05
        if key in ('M04', 'M05', 'M06'):
            np.savez_compressed(os.path.join(SUB['arrays'], f'recon_{flag}_{tag}_{key}.npz'), recon=XH.numpy())
        if key in ('M04', 'M05'):
            np.savez_compressed(os.path.join(SUB['arrays'], f'cipher_{flag}_{tag}_{key}.npz'), cipher=C8.numpy())
        if key in ('M04', 'M06'):
            np.savez_compressed(os.path.join(SUB['arrays'], f'intermediate_u_{flag}_{tag}_{key}.npz'), u=U8.numpy())
        if key in ('M01', 'M04', 'M05', 'M06') and (seed in (None, CFG['seeds'][0])):
            dd = os.path.join(SUB['images'], 'test_samples', flag, key); os.makedirs(dd, exist_ok=True)
            for i in range(min(CFG['n_save_images'], len(test8))):
                for arr, nm in ((C8[i], 'stored'), (XH[i], 'reconstructed')):
                    a = arr.numpy(); Image.fromarray(a[0] if a.shape[0] == 1 else a.transpose(1, 2, 0)).save(os.path.join(dd, f'{i:03d}_{nm}.png'))
    if seed is not None:
        s = pd.DataFrame(rows).set_index('config')
        for a, b in (('M01', 'M04'), ('M02', 'M04'), ('M03', 'M04'), ('M06', 'M07')):
            assert np.isclose(s.loc[a, 'PSNR'], s.loc[b, 'PSNR']) and np.isclose(s.loc[a, 'SSIM'], s.loc[b, 'SSIM']), 'lossless chaotic stage violated'
    out = pd.DataFrame(rows); atomic_csv(out, summ_p); log(f'evaluated {flag} {tag}'); return out

RESULTS = []
for flag in DATASETS:
    RESULTS.append(evaluate_seed(flag, None))
    for seed in CFG['seeds']:
        RESULTS.append(evaluate_seed(flag, seed))
        if DEVICE.type == 'cuda': torch.cuda.empty_cache()
RESULTS = pd.concat(RESULTS, ignore_index=True)
# uniform-noise reference (entropy ceiling / correlation floor at this size)
ref_rows = []
for flag in DATASETS:
    U = torch.randint(0, 256, DATA[flag]['test'].shape, dtype=torch.uint8, generator=torch.Generator().manual_seed(42)); cu = adjacent_corr(U)
    ref_rows.append(dict(dataset=flag, seed='NA', config='REF', name='Uniform random 8-bit images (reference)', Entropy=float(entropy_uint8(U).mean()),
                         Corr_H=float(np.nanmean(cu[:, 0])), Corr_V=float(np.nanmean(cu[:, 1])), Corr_D=float(np.nanmean(cu[:, 2])),
                         NPCR=100 * (1 - 1/256), UACI=100 * (65535 / 768) / 255))
RESULTS = pd.concat([RESULTS, pd.DataFrame(ref_rows)], ignore_index=True)
RESULTS['seed'] = RESULTS['seed'].astype(str)   # 'NA' for seed-independent rows (M05, REF)
atomic_csv(RESULTS, os.path.join(SUB['metrics'], 'all_results_per_seed.csv'))
print(RESULTS[['dataset', 'seed', 'config', 'PSNR', 'SSIM', 'Entropy', 'Corr_H', 'Corr_V', 'Corr_D', 'NPCR', 'UACI', 'u_changed_pct']].round(4).to_string(index=False))

# ======================================================================
# Notebook code cell 18 of 27 (execution count: 18)
# ======================================================================
METRICS = ['PSNR', 'SSIM', 'Entropy', 'Corr_H', 'Corr_V', 'Corr_D', 'NPCR', 'UACI', 'u_changed_pct', 'Entropy_u']
def t_ci(v, conf=0.95):
    v = np.asarray(v, float); n = len(v)
    if n < 2 or not np.all(np.isfinite(v)): return (np.nan, np.nan)
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * v.std(ddof=1) / np.sqrt(n); return (v.mean() - h, v.mean() + h)
def holm(p):
    p = np.asarray(p, float); m = np.sum(np.isfinite(p)); order = np.argsort(np.where(np.isfinite(p), p, np.inf)); adj = np.full_like(p, np.nan); run = 0.0
    for rank, i in enumerate(order):
        if not np.isfinite(p[i]): continue
        run = max(run, min(1.0, (m - rank) * p[i])); adj[i] = run
    return adj

per_seed = RESULTS[RESULTS.config.isin(SCI['configs']) & (RESULTS.seed != 'NA')].copy(); per_seed['seed'] = per_seed.seed.astype(int)
srows = []
for (flag, cfgk), g in per_seed.groupby(['dataset', 'config']):
    for m in METRICS:
        v = g.sort_values('seed')[m].values.astype(float)
        if np.all(np.isnan(v)): continue
        lo, hi = t_ci(v)
        srows.append(dict(dataset=flag, config=cfgk, metric=m, **{f'seed{s}': x for s, x in zip(sorted(g.seed), v)},
                          mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan, ci95_low=lo, ci95_high=hi, n_seeds=len(v)))
m05 = RESULTS[RESULTS.config == 'M05']
for _, r in m05.iterrows():
    for m in METRICS:
        if pd.notna(r.get(m, np.nan)): srows.append(dict(dataset=r.dataset, config='M05', metric=m, mean=r[m], sd=0.0, n_seeds='seed-independent'))
SEED_STATS = pd.DataFrame(srows); atomic_csv(SEED_STATS, os.path.join(SUB['analysis'], 'seed_statistics.csv'))

prow = []
for flag in DATASETS:
    a = per_seed[(per_seed.dataset == flag) & (per_seed.config == 'M04')].set_index('seed').sort_index()
    b = per_seed[(per_seed.dataset == flag) & (per_seed.config == 'M06')].set_index('seed').sort_index()
    for m in ['PSNR', 'SSIM', 'NPCR', 'UACI', 'u_changed_pct', 'Entropy', 'Corr_H', 'Corr_V', 'Corr_D']:
        d = (a[m] - b[m]).values.astype(float); lo, hi = t_ci(d); sd = d.std(ddof=1) if len(d) > 1 else np.nan
        p = stats.ttest_rel(a[m].values, b[m].values).pvalue if len(d) > 1 and sd > 0 else np.nan
        prow.append(dict(dataset=flag, metric=m, comparison='M04 - M06', **{f'diff_seed{s}': x for s, x in zip(a.index, d)},
                         mean_diff=d.mean(), sd_diff=sd, ci95_low=lo, ci95_high=hi, d_z=d.mean() / sd if sd and sd > 0 else np.nan,
                         p_paired_t_exploratory=p))
    # entropy of the intermediate image with vs without adversarial loss (M01 vs M07)
    a1 = per_seed[(per_seed.dataset == flag) & (per_seed.config == 'M01')].set_index('seed').sort_index()
    b1 = per_seed[(per_seed.dataset == flag) & (per_seed.config == 'M07')].set_index('seed').sort_index()
    for m in ['Entropy', 'Corr_H', 'Corr_V', 'Corr_D']:
        d = (a1[m] - b1[m]).values.astype(float); lo, hi = t_ci(d); sd = d.std(ddof=1) if len(d) > 1 else np.nan
        prow.append(dict(dataset=flag, metric=m + ' of u', comparison='M01 - M07', **{f'diff_seed{s}': x for s, x in zip(a1.index, d)},
                         mean_diff=d.mean(), sd_diff=sd, ci95_low=lo, ci95_high=hi, d_z=d.mean() / sd if sd and sd > 0 else np.nan,
                         p_paired_t_exploratory=stats.ttest_rel(a1[m].values, b1[m].values).pvalue if len(d) > 1 and sd > 0 else np.nan))
PAIRED = pd.DataFrame(prow); PAIRED['p_holm'] = holm(PAIRED.p_paired_t_exploratory.values)
PAIRED['note'] = 'exploratory; n = number of seeds; Holm across all rows'
atomic_csv(PAIRED, os.path.join(SUB['analysis'], 'paired_seed_differences.csv'))

wrows = []
for flag in DATASETS:
    for seed in CFG['seeds']:
        A = pd.read_csv(os.path.join(SUB['metrics'], 'per_image', f'{flag}_seed{seed}_M04.csv'))
        B = pd.read_csv(os.path.join(SUB['metrics'], 'per_image', f'{flag}_seed{seed}_M06.csv'))
        for m in ['PSNR', 'SSIM']:
            d = (A[m] - B[m]).values; d = d[np.isfinite(d)]; nz = d[d != 0]
            if len(nz) < 2: continue
            w = stats.wilcoxon(nz); rk = stats.rankdata(np.abs(nz)); rbc = (rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum()
            wrows.append(dict(dataset=flag, seed=seed, metric=m, n_images=len(d), median_diff=float(np.median(d)), mean_diff=float(d.mean()),
                              frac_M04_better=float((d > 0).mean()), wilcoxon_p=float(w.pvalue), rank_biserial=float(rbc)))
WILC = pd.DataFrame(wrows); WILC['p_holm'] = holm(WILC.wilcoxon_p.values)
WILC['note'] = 'per-image, within one trained model; not evidence across seeds'
atomic_csv(WILC, os.path.join(SUB['analysis'], 'per_image_wilcoxon_M04_vs_M06.csv'))

# NPCR explained by unchanged intermediate images: NPCR_pred = (share of pairs with changed u) x NPCR of the pairs where u changed
nrows = []
for f in sorted(glob.glob(os.path.join(SUB['metrics'], 'per_pair', '*_M0[46].csv'))):
    pp = pd.read_csv(f); base = os.path.basename(f)[:-4]; flag, sd, cfgk = base.split('_')
    nrows.append(dict(dataset=flag, seed=sd, config=cfgk, u_changed_pct=pp.u_changed.mean() * 100, NPCR=pp.NPCR.mean(),
                      NPCR_given_u_changed=pp.NPCR[pp.u_changed].mean(), NPCR_given_u_unchanged=pp.NPCR[~pp.u_changed].mean() if (~pp.u_changed).any() else np.nan,
                      NPCR_pred_ideal=pp.u_changed.mean() * 100 * (1 - 1/256)))
ABSORB = pd.DataFrame(nrows); atomic_csv(ABSORB, os.path.join(SUB['analysis'], 'npcr_absorption.csv'))
print(PAIRED.round(4).to_string(index=False)); print(ABSORB.round(3).to_string(index=False))

# ======================================================================
# Notebook code cell 19 of 27 (execution count: 20)
# ======================================================================
def perturb_copy(model, eps, pseed):
    m = copy.deepcopy(model)
    if eps == 0: return m
    with torch.no_grad():
        for k, p in enumerate(m.parameters()):
            g = torch.Generator(device='cpu').manual_seed(pseed * 1000 + k)
            scale = float(p.detach().float().std()) if p.numel() > 1 else float(p.detach().float().abs().reshape(()))
            noise = torch.randn(p.shape, generator=g)                      # drawn on CPU for reproducibility
            p.add_((eps * scale * noise).to(device=p.device, dtype=p.dtype))
    return m

def sensitivity(flag, seed, tag):
    out_p = os.path.join(SUB['sensitivity'], f'weight_sensitivity_{flag}_seed{seed}_{tag}.csv')
    if os.path.exists(out_p): return pd.read_csv(out_p)
    test8 = DATA[flag]['test']; ch = test8.shape[1]
    G_E, G_D, _ = load_models(flag, seed, tag); ref = Pipeline('ref', ch, G_E, G_D, True, True)
    C_ref = run_batched(ref.encrypt, test8); U_ref = run_batched(ref.intermediate, test8); rows = []
    for eps in CFG['sensitivity']['levels']:
        for ps in (CFG['sensitivity']['perturb_seeds'] if eps > 0 else [0]):
            Dp = perturb_copy(G_D, eps, ps).eval()
            XH = run_batched(lambda u8: to_uint8(Dp(from_uint8(u8))), U_ref)
            pA = psnr_uint8(test8, XH)
            rows.append(dict(experiment='A_decoder_perturbed', eps=eps, perturb_seed=ps, PSNR=_mean_finite(pA),
                             SSIM=float(ssim_map_mean(test8.float(), XH.float(), 255.).mean())))
            Ep = perturb_copy(G_E, eps, ps).eval(); pipe = Pipeline('pert', ch, Ep, G_D, True, True)
            C_new = run_batched(pipe.encrypt, test8); U_new = run_batched(pipe.intermediate, test8)
            XH2 = run_batched(lambda u8: to_uint8(G_D(from_uint8(u8))), U_new)
            rows.append(dict(experiment='B_encoder_perturbed', eps=eps, perturb_seed=ps,
                             NPCR_vs_reference=float((C_new != C_ref).float().mean() * 100),
                             UACI_vs_reference=float(((C_new.float() - C_ref.float()).abs() / 255).mean() * 100),
                             u_changed_pct=float((U_new != U_ref).flatten(1).any(1).float().mean() * 100),
                             PSNR=_mean_finite(psnr_uint8(test8, XH2)), SSIM=float(ssim_map_mean(test8.float(), XH2.float(), 255.).mean())))
            del Dp, Ep
    bad = ChaosCipher(ch, 64, dict(CFG['chaos_key'], x0=CFG['chaos_key']['x0'] + CFG['sensitivity']['key_delta_x0']))
    U_bad = run_batched(bad.decrypt, C_ref); XH3 = run_batched(lambda u8: to_uint8(G_D(from_uint8(u8))), U_bad)
    rows.append(dict(experiment='D_chaotic_key_x0_plus_1e-10', eps=np.nan, perturb_seed=np.nan, u_wrong_pixels_pct=float((U_bad != U_ref).float().mean() * 100),
                     PSNR=_mean_finite(psnr_uint8(test8, XH3)), SSIM=float(ssim_map_mean(test8.float(), XH3.float(), 255.).mean())))
    out = pd.DataFrame(rows).assign(dataset=flag, seed=seed, model=tag); atomic_csv(out, out_p); return out

SENS = []
for flag in DATASETS:
    for seed in CFG['seeds']:
        for tag in TRAIN_TAGS:
            SENS.append(sensitivity(flag, seed, tag))
SENS = pd.concat(SENS, ignore_index=True); atomic_csv(SENS, os.path.join(SUB['sensitivity'], 'weight_sensitivity_all.csv'))

cross_p = os.path.join(SUB['sensitivity'], 'cross_seed_decoder.csv')
if not os.path.exists(cross_p):
    crow = []
    for flag in DATASETS:
        test8 = DATA[flag]['test']
        for tag in TRAIN_TAGS:
            models = {s: load_models(flag, s, tag) for s in CFG['seeds']}
            for sa in CFG['seeds']:
                U = run_batched(lambda x: to_uint8(models[sa][0](from_uint8(x))), test8)
                for sb in CFG['seeds']:
                    XH = run_batched(lambda u8: to_uint8(models[sb][1](from_uint8(u8))), U)
                    crow.append(dict(dataset=flag, model=tag, encoder_seed=sa, decoder_seed=sb, matched=sa == sb,
                                     PSNR=_mean_finite(psnr_uint8(test8, XH)), SSIM=float(ssim_map_mean(test8.float(), XH.float(), 255.).mean())))
    atomic_csv(pd.DataFrame(crow), cross_p)
CROSS = pd.read_csv(cross_p)
SENS_SUM = SENS[SENS.experiment != 'D_chaotic_key_x0_plus_1e-10'].groupby(['dataset', 'model', 'experiment', 'eps']).agg(
    PSNR_mean=('PSNR', 'mean'), PSNR_sd=('PSNR', 'std'), SSIM_mean=('SSIM', 'mean'), SSIM_sd=('SSIM', 'std'),
    NPCR_vs_ref_mean=('NPCR_vs_reference', 'mean'), u_changed_pct_mean=('u_changed_pct', 'mean'), n=('PSNR', 'count')).reset_index()
atomic_csv(SENS_SUM, os.path.join(SUB['sensitivity'], 'weight_sensitivity_summary.csv'))
print(SENS_SUM.round(3).to_string(index=False)); print(CROSS.groupby(['dataset', 'model', 'matched'])[['PSNR', 'SSIM']].mean().round(3))

# ======================================================================
# Notebook code cell 20 of 27 (execution count: 21)
# ======================================================================
def stage_trace(flag, seed):
    p = os.path.join(SUB['arrays'], f'stage_trace_{flag}_seed{seed}.npz')
    if os.path.exists(p): return dict(np.load(p, allow_pickle=False))
    n = CFG['n_trace_images']; x8 = DATA[flag]['test'][:n].to(DEVICE); ch = x8.shape[1]
    G_E, G_D, _ = load_models(flag, seed, 'gan'); cc = ChaosCipher(ch, 64, CFG['chaos_key'])
    with torch.no_grad():
        x = from_uint8(x8); y = G_E(x); u = to_uint8(y); fwd, inv = cc.trace(u); u_hat = inv[-1][1]
        assert torch.equal(u_hat, u), 'recovered intermediate image differs from u'
        assert torch.equal(fwd[-1][1], cc.encrypt(u))
        xh = G_D(from_uint8(u_hat)); I_hat = to_uint8(xh)
    T = dict(original=x8.cpu().numpy(), normalised=x.cpu().numpy().astype(np.float32), generator_output=y.float().cpu().numpy(),
             quantised_u=u.cpu().numpy())
    for nm, t in fwd: T[nm] = t.cpu().numpy()
    T['stored_cipher'] = fwd[-1][1].cpu().numpy()
    for nm, t in inv: T[nm] = t.cpu().numpy()
    T['recovered_u'] = u_hat.cpu().numpy(); T['decoder_output'] = xh.float().cpu().numpy(); T['reconstructed'] = I_hat.cpu().numpy()
    T['abs_error'] = np.abs(T['original'].astype(np.int16) - T['reconstructed'].astype(np.int16)).astype(np.uint8)
    np.savez_compressed(p, **T)
    dd = os.path.join(SUB['images'], 'stages', flag); os.makedirs(dd, exist_ok=True)
    for k, v in T.items():
        for i in range(v.shape[0]):
            a = v[i]
            if a.dtype != np.uint8: a = np.clip((a + 1) * 127.5, 0, 255).round().astype(np.uint8)
            Image.fromarray(a[0] if a.shape[0] == 1 else a.transpose(1, 2, 0)).save(os.path.join(dd, f'img{i}_{k}.png'))
    return T

TRACES = {flag: stage_trace(flag, CFG['seeds'][0]) for flag in DATASETS}
srows = []
for flag, T in TRACES.items():
    for k, v in T.items():
        e = float(entropy_uint8(torch.from_numpy(v[:1])).item()) if v.dtype == np.uint8 else np.nan
        srows.append(dict(dataset=flag, stage=k, shape='x'.join(map(str, v.shape[1:])), dtype=str(v.dtype), min=float(v.min()), max=float(v.max()),
                          mean=float(v.mean()), entropy_img0=e, n_unique_img0=int(len(np.unique(v[0])))))
STAGE_TABLE = pd.DataFrame(srows); atomic_csv(STAGE_TABLE, os.path.join(TAB_DIR, 'T_stage_trace_summary.csv'))
print(STAGE_TABLE.round(3).to_string(index=False))

# ======================================================================
# Notebook code cell 21 of 27 (execution count: 22)
# ======================================================================
SHOW = [('original', 'Original $I$'), ('generator_output', '$y=G_E(x)$'), ('quantised_u', 'Quantised $u$'),
        ('diffusion_r1', 'Diffusion r1'), ('ccm_r1', 'CCM r1'), ('ccm_r2', 'CCM r2'), ('stored_cipher', 'Stored $E$ (r3)'),
        ('recovered_u', 'Recovered $\\hat u$'), ('reconstructed', 'Reconstructed $\\hat I$'), ('abs_error', '$|I-\\hat I|$')]
def to_display(a):
    a = a if a.dtype == np.uint8 else np.clip((a + 1) * 127.5, 0, 255).astype(np.uint8)
    return a[0] if a.shape[0] == 1 else a.transpose(1, 2, 0)
for flag, T in TRACES.items():
    fig, ax = plt.subplots(2, len(SHOW), figsize=(7.2, 2.15), gridspec_kw=dict(height_ratios=[1, 0.62]))
    for j, (k, title) in enumerate(SHOW):
        a = T[k][0]; disp = to_display(a)
        if k == 'abs_error': ax[0, j].imshow(disp if disp.ndim == 2 else disp.max(-1), cmap='magma', vmin=0, vmax=max(1, int(disp.max())))
        else: ax[0, j].imshow(disp, cmap='gray' if disp.ndim == 2 else None, vmin=0, vmax=255)
        ax[0, j].set_xticks([]); ax[0, j].set_yticks([]); ax[0, j].set_title(title, fontsize=6.3)
        vals = a.flatten(); rng = (-1, 1) if a.dtype != np.uint8 else (0, 255)
        ax[1, j].hist(vals, bins=64, range=rng, color='#1f4e79', linewidth=0); ax[1, j].set_yticks([]); ax[1, j].tick_params(labelsize=5)
        e = entropy_uint8(torch.from_numpy(T[k][:1])).item() if a.dtype == np.uint8 else None
        rng_txt = f'[{int(a.min())}, {int(a.max())}]' if a.dtype == np.uint8 else f'[{a.min():.2f}, {a.max():.2f}]'
        lab = f"{'×'.join(map(str, a.shape))}\n{rng_txt}" + (f"\nH = {e:.2f}" if e is not None else '\nfloat32')
        ax[1, j].set_xlabel(lab, fontsize=5.5)
    fig.suptitle(f'{DNAME[flag]}: internal stages of the proposed pipeline (test image 0, seed {CFG["seeds"][0]})', fontsize=7.5)
    fig.tight_layout(pad=0.3, w_pad=0.2); savefig(fig, f'F02_stages_{flag}')

# ======================================================================
# Notebook code cell 22 of 27 (execution count: 23)
# ======================================================================
def load_recon(flag, seed, key):
    tag = f'seed{seed}' if seed is not None else 'seedNA'
    return np.load(os.path.join(SUB['arrays'], f'recon_{flag}_{tag}_{key}.npz'))['recon']
ERR_ROWS = []
for flag in DATASETS:
    test8 = DATA[flag]['test'].numpy().astype(np.int16); seed0 = CFG['seeds'][0]
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 1.9))
    for k, key in enumerate(['M04', 'M06']):
        for s_i, seed in enumerate(CFG['seeds']):
            pim = pd.read_csv(os.path.join(SUB['metrics'], 'per_image', f'{flag}_seed{seed}_{key}.csv'))
            pos = k * (len(CFG['seeds']) + 1) + s_i
            vp = ax[0].violinplot(pim.PSNR[np.isfinite(pim.PSNR)], positions=[pos], widths=0.8, showmedians=True)
            for part in ('cmedians', 'cmins', 'cmaxes', 'cbars'): vp[part].set_color('k'); vp[part].set_linewidth(0.6)
            for b in vp['bodies']: b.set_facecolor('#1f4e79' if key == 'M04' else '#9a9a9a'); b.set_alpha(0.6)
            vs = ax[1].violinplot(pim.SSIM, positions=[pos], widths=0.8, showmedians=True)
            for part in ('cmedians', 'cmins', 'cmaxes', 'cbars'): vs[part].set_color('k'); vs[part].set_linewidth(0.6)
            for b in vs['bodies']: b.set_facecolor('#1f4e79' if key == 'M04' else '#9a9a9a'); b.set_alpha(0.6)
    ticks = [k * (len(CFG['seeds']) + 1) + s for k in range(2) for s in range(len(CFG['seeds']))]
    for a, lab in ((ax[0], 'Per-image PSNR (dB)'), (ax[1], 'Per-image SSIM')):
        a.set_xticks(ticks); a.set_xticklabels([f'{m}\ns{s}' for m in ('M04', 'M06') for s in CFG['seeds']], fontsize=5.5); a.set_ylabel(lab)
    R4 = load_recon(flag, seed0, 'M04').astype(np.int16)
    mae_map = np.abs(test8 - R4).mean(axis=(0, 1)); bias_map = (R4 - test8).mean(axis=(0, 1))
    im = ax[2].imshow(mae_map, cmap='magma'); ax[2].set_title('Mean |error| map, M04', fontsize=7); ax[2].axis('off'); plt.colorbar(im, ax=ax[2], fraction=0.046)
    pim = pd.read_csv(os.path.join(SUB['metrics'], 'per_image', f'{flag}_seed{seed0}_M04.csv'))
    ax[3].scatter(pim.mean_intensity, pim.MAE, s=3, alpha=0.4, color='#1f4e79'); ax[3].set_xlabel('Mean image intensity'); ax[3].set_ylabel('MAE (grey levels)')
    rho = stats.spearmanr(pim.mean_intensity, pim.MAE); ax[3].set_title(f'Spearman ρ = {rho.correlation:.2f}', fontsize=7)
    fig.suptitle(f'{DNAME[flag]}: reconstruction error (test split)', fontsize=8); fig.tight_layout(pad=0.4); savefig(fig, f'F03_error_analysis_{flag}')
    np.savez_compressed(os.path.join(SUB['arrays'], f'error_maps_{flag}_seed{seed0}_M04.npz'), mean_abs_error=mae_map, mean_signed_error=bias_map)
    # percentile examples
    order = pim.PSNR.rank(method='first').values; qs = {}
    for q in (10, 50, 90):
        target = np.nanpercentile(pim.PSNR[np.isfinite(pim.PSNR)], q); qs[q] = int(np.nanargmin(np.abs(pim.PSNR.values - target)))
    fig, ax = plt.subplots(3, 4, figsize=(4.2, 3.3))
    for r, (q, i) in enumerate(qs.items()):
        o = test8[i].astype(np.uint8); rec = R4[i].astype(np.uint8); err = np.abs(test8[i] - R4[i]).max(0)
        show_uint8(ax[r, 0], o, 'Original' if r == 0 else None); show_uint8(ax[r, 1], rec, 'M04 recon.' if r == 0 else None)
        ax[r, 2].imshow(err, cmap='magma', vmin=0, vmax=max(1, int(np.percentile(err, 99)))); ax[r, 2].axis('off')
        if r == 0: ax[r, 2].set_title('|error|', fontsize=7)
        sgn = (R4[i] - test8[i]).mean(0); ax[r, 3].imshow(sgn, cmap='RdBu_r', vmin=-40, vmax=40); ax[r, 3].axis('off')
        if r == 0: ax[r, 3].set_title('signed error', fontsize=7)
        ax[r, 0].set_ylabel(f'P{q}: {pim.PSNR[i]:.1f} dB', fontsize=6)
        ERR_ROWS.append(dict(dataset=flag, percentile=q, test_index=i, PSNR=pim.PSNR[i], SSIM=pim.SSIM[i]))
    fig.suptitle(f'{DNAME[flag]}: images at the 10th/50th/90th PSNR percentile (M04, seed {seed0})', fontsize=7); fig.tight_layout(pad=0.3)
    savefig(fig, f'F04_error_examples_{flag}')
atomic_csv(pd.DataFrame(ERR_ROWS), os.path.join(TAB_DIR, 'T_error_example_selection.csv'))

# ======================================================================
# Notebook code cell 23 of 27 (execution count: 24)
# ======================================================================
def sync():
    if DEVICE.type == 'cuda': torch.cuda.synchronize()

def time_stage(fn, inputs, warm, reps):
    for b in inputs[:warm]: fn(b)
    sync(); out = []
    for _ in range(reps):
        sync(); t0 = time.perf_counter()
        for b in inputs: fn(b)
        sync(); out.append(time.perf_counter() - t0)
    return np.array(out)

TIMING_P = os.path.join(SUB['timing'], 'timing_stagewise.csv')
if not os.path.exists(TIMING_P):
    trows = []; TC = CFG['timing']
    for flag in DATASETS:
        test8 = DATA[flag]['test']; ch = test8.shape[1]; N = len(test8); bs = TC['batch_size']
        G_E, G_D, _ = load_models(flag, TC['seed_for_timing'], 'gan'); cc = ChaosCipher(ch, 64, CFG['chaos_key'])
        host = [b.pin_memory() if DEVICE.type == 'cuda' else b for b in batches(test8, bs, False)]
        dev = [b.to(DEVICE) for b in host]
        with torch.no_grad():
            ys = [G_E(from_uint8(b)) for b in dev]; us = [to_uint8(y) for y in ys]; cs = [cc.encrypt(u) for u in us]
            cs_host = [c.cpu() for c in cs]
            if DEVICE.type == 'cuda': cs_host = [c.pin_memory() for c in cs_host]
            def diff_only(u):
                v = u.long()
                for r in range(cc.R): v = cc.diffuse_round(v, r)
                return v
            def perm_only(u):
                v = u.long()
                for r in range(cc.R): v = cc.permute(v)
                return v
            stages = {
                'H2D transfer': (lambda b: b.to(DEVICE, non_blocking=True), host),
                'Normalise + G_E': (lambda b: G_E(from_uint8(b)), dev),
                'Quantisation': (lambda y: to_uint8(y), ys),
                'Logistic diffusion (3 rounds)': (diff_only, us),
                'CCM permutation (3 rounds)': (perm_only, us),
                'Full chaotic stage (forward)': (cc.encrypt, us),
                'Inverse chaotic stage': (cc.decrypt, cs),
                'G_D + rescale': (lambda u: to_uint8(G_D(from_uint8(u))), us),
                'D2H transfer': (lambda c: c.cpu(), cs),
                'End-to-end encryption (host to host)': (lambda b: cc.encrypt(to_uint8(G_E(from_uint8(b.to(DEVICE))))).cpu(), host),
                'End-to-end decryption (host to host)': (lambda c: to_uint8(G_D(from_uint8(cc.decrypt(c.to(DEVICE))))).cpu(), cs_host),
                'M05 end-to-end encryption (no GAN)': (lambda b: cc.encrypt(b.to(DEVICE)).cpu(), host),
                'M05 end-to-end decryption (no GAN)': (lambda c: cc.decrypt(c.to(DEVICE)).cpu(), cs_host),
            }
            for name, (fn, inp) in stages.items():
                t = time_stage(fn, inp, TC['warmup_batches'], TC['repeats'])
                trows.append(dict(dataset=flag, stage=name, ms_per_image_mean=1000 * t.mean() / N, ms_per_image_sd=1000 * t.std(ddof=1) / N if len(t) > 1 else np.nan,
                                  ms_per_image_min=1000 * t.min() / N, ms_per_image_max=1000 * t.max() / N, n_images=N, batch_size=bs,
                                  repeats=TC['repeats'], warmup_batches=TC['warmup_batches'], device=ENV['device']))
            ks = []
            for _ in range(TC['repeats']):
                t0 = time.perf_counter(); logistic_keystream(cc.R * ch * 64 * 64, **{k: CFG['chaos_key'][k] for k in ['x0', 'mu', 'k_digits', 'transient']}); ks.append(time.perf_counter() - t0)
            ks = np.array(ks)
            trows.append(dict(dataset=flag, stage='Keystream generation (CPU, once per key)', ms_per_image_mean=np.nan, ms_once_mean=1000 * ks.mean(),
                              ms_once_sd=1000 * ks.std(ddof=1) if len(ks) > 1 else np.nan, repeats=TC['repeats'], device='cpu'))
        del dev, ys, us, cs
    atomic_csv(pd.DataFrame(trows), TIMING_P)
TIMING = pd.read_csv(TIMING_P); print(TIMING.round(4).to_string(index=False))

# ======================================================================
# Notebook code cell 24 of 27 (execution count: 25)
# ======================================================================
class SmallCNN(nn.Module):
    def __init__(self, ch, n_classes):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
        self.f = nn.Sequential(blk(ch, 32), blk(32, 32), nn.MaxPool2d(2), blk(32, 64), nn.MaxPool2d(2), blk(64, 128), nn.MaxPool2d(2),
                               blk(128, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes))
    def forward(self, x): return self.f(x)

@torch.no_grad()
def clf_predict(model, x8, bs=512):
    model.eval(); return torch.cat([torch.softmax(model(from_uint8(b.to(DEVICE))).float(), 1).cpu() for b in batches(x8, bs, False)]).numpy()

def clf_metrics(y, prob, n_classes):
    pred = prob.argmax(1)
    try:
        auc = skm.roc_auc_score(y, prob[:, 1]) if n_classes == 2 else skm.roc_auc_score(y, prob, multi_class='ovr', average='macro', labels=list(range(n_classes)))
    except ValueError:
        auc = np.nan
    p, r, f, _ = skm.precision_recall_fscore_support(y, pred, average='macro', zero_division=0, labels=list(range(n_classes)))
    return dict(accuracy=skm.accuracy_score(y, pred), balanced_accuracy=skm.balanced_accuracy_score(y, pred), macro_precision=p,
                macro_recall=r, macro_f1=f, auc=auc), skm.confusion_matrix(y, pred, labels=list(range(n_classes)))

def train_classifier(flag):
    d = os.path.join(SUB['classifier'], flag); os.makedirs(d, exist_ok=True); best_p = os.path.join(d, 'classifier_best.pt')
    s = DATA[flag]; ch = s['train'].shape[1]; nc = s['n_classes']; CC = CFG['classifier']
    model = SmallCNN(ch, nc).to(DEVICE)
    if os.path.exists(os.path.join(d, 'COMPLETE.json')):
        model.load_state_dict(try_load(best_p)['model']); return model
    seed_everything(CC['seed']); model = SmallCNN(ch, nc).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=CC['lr'], weight_decay=CC['weight_decay'])
    ytr = torch.from_numpy(s['train_labels'][:, 0].astype(np.int64)); yv = s['val_labels'][:, 0].astype(np.int64)
    gen = torch.Generator().manual_seed(CC['seed']); hist, best = [], -1
    for ep in range(1, CC['epochs'] + 1):
        model.train(); idx = torch.randperm(len(ytr), generator=gen); tl = 0.; nb = 0
        for i in range(0, len(idx), CC['batch_size']):
            j = idx[i:i + CC['batch_size']]; xb = from_uint8(s['train'][j].to(DEVICE)); yb = ytr[j].to(DEVICE)
            loss = F.cross_entropy(model(xb), yb); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tl += float(loss); nb += 1
        m, _ = clf_metrics(yv, clf_predict(model, s['val']), nc); hist.append(dict(epoch=ep, train_loss=tl / nb, **{f'val_{k}': v for k, v in m.items()}))
        score = m['auc'] if np.isfinite(m['auc']) else m['accuracy']
        if score > best:
            best = score; safe_torch_save(dict(model=model.state_dict(), epoch=ep, val=m), best_p)
    atomic_csv(pd.DataFrame(hist), os.path.join(d, 'classifier_history.csv'))
    ck = try_load(best_p); model.load_state_dict(ck['model'])
    atomic_json(os.path.join(d, 'COMPLETE.json'), dict(best_epoch=ck['epoch'], val=ck['val'], params=n_params(model), config=CC))
    log(f'classifier {flag}: best epoch {ck["epoch"]}, val {ck["val"]}'); return model

CLF_P = os.path.join(SUB['classifier'], 'classifier_results.csv')
if not os.path.exists(CLF_P):
    crows = []
    for flag in DATASETS:
        model = train_classifier(flag); s = DATA[flag]; y = s['test_labels'][:, 0].astype(np.int64); nc = s['n_classes']
        p_orig = clf_predict(model, s['test']); inputs = [('original', 'NA', s['test'].numpy())]
        inputs.append(('M05', 'NA', load_recon(flag, None, 'M05')))
        for seed in CFG['seeds']:
            for key in ('M04', 'M06'): inputs.append((key, seed, load_recon(flag, seed, key)))
        for name, seed, arr in inputs:
            prob = p_orig if name == 'original' else clf_predict(model, torch.from_numpy(arr)); m, cm = clf_metrics(y, prob, nc)
            agree = float((prob.argmax(1) == p_orig.argmax(1)).mean())
            crows.append(dict(dataset=flag, input=name, seed=seed, **m, agreement_with_original_pred=agree, n_test=len(y)))
            np.save(os.path.join(SUB['classifier'], flag, f'confusion_{name}_seed{seed}.npy'), cm)
            atomic_csv(pd.DataFrame(prob, columns=[f'p_class{k}' for k in range(nc)]).assign(label=y, pred=prob.argmax(1)),
                       os.path.join(SUB['classifier'], flag, f'predictions_{name}_seed{seed}.csv'))
    atomic_csv(pd.DataFrame(crows), CLF_P)
CLF = pd.read_csv(CLF_P)
chk = CLF[CLF.input.isin(['original', 'M05'])].groupby('dataset')['accuracy'].nunique()
assert (chk == 1).all(), 'M05 (exact reconstruction) must give exactly the same classifier results as the original images'
print(CLF.round(4).to_string(index=False))

# ======================================================================
# Notebook code cell 25 of 27 (execution count: 26)
# ======================================================================
HIST = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(SUB['histories'], '*.csv')))], ignore_index=True)
atomic_csv(HIST, os.path.join(SUB['analysis'], 'training_histories_all.csv'))
CA, CN, CD = '#1f4e79', '#9a9a9a', '#c55a11'
fig, ax = plt.subplots(4, len(DATASETS), figsize=(7.2, 6.6), sharex=True)
ax = np.atleast_2d(ax)
for j, flag in enumerate(DATASETS):
    for tag, col, lab in (('gan', CA, 'with adversarial loss (M04)'), ('gan_noadv', CN, 'without (M06)')):
        g = HIST[(HIST.dataset == flag) & (HIST.model == tag)].groupby('epoch').val_psnr
        m, s = g.mean(), g.std(ddof=1); ax[0, j].plot(m.index, m.values, color=col, lw=1.1, label=lab); ax[0, j].fill_between(m.index, m - s, m + s, color=col, alpha=0.2, lw=0)
    g = HIST[(HIST.dataset == flag) & (HIST.model == 'gan') & (HIST.epoch > WARMUP_EPOCHS)]
    for col_name, col, lab, axr in (('L_adv', CA, 'generator adversarial loss', 1), ('L_D', CD, 'discriminator loss', 1),
                                     ('D_real_prob', CD, 'σ(D(noise))', 2), ('D_fake_prob', CA, 'σ(D(ŷ))', 2), ('D_acc', 'k', 'D accuracy', 2)):
        mm = g.groupby('epoch')[col_name]; m, s = mm.mean(), mm.std(ddof=1)
        ax[axr, j].plot(m.index, m.values, color=col, lw=1.1, label=lab, ls='--' if col_name == 'D_acc' else '-', marker='.', ms=2); ax[axr, j].fill_between(m.index, m - s, m + s, color=col, alpha=0.15, lw=0)
    for col_name, col, lab in (('gradnorm_GE', CA, '‖∇G_E‖'), ('gradnorm_GD', CN, '‖∇G_D‖'), ('gradnorm_D', CD, '‖∇D‖')):
        mm = HIST[(HIST.dataset == flag) & (HIST.model == 'gan')].groupby('epoch')[col_name]; ax[3, j].plot(mm.mean().index, mm.mean().values, color=col, lw=1, label=lab)
    ax[3, j].set_yscale('log'); ax[0, j].set_title(DNAME[flag]); ax[3, j].set_xlabel('Epoch')
    for r in range(4): ax[r, j].axvspan(0.5, WARMUP_EPOCHS + 0.5, color='0.93', zorder=0)
ax[0, 0].set_ylabel('Val. PSNR (dB)'); ax[1, 0].set_ylabel('BCE loss'); ax[2, 0].set_ylabel('Probability / acc.'); ax[3, 0].set_ylabel('Gradient norm')
for r in range(4): ax[r, 0].legend(fontsize=5.5, loc='best')
fig.suptitle(f'Training behaviour, mean ± SD over seeds {CFG["seeds"]} (grey: reconstruction-first warm-up)', fontsize=8); fig.tight_layout(pad=0.4, rect=[0, 0, 1, 0.965])
savefig(fig, 'F05_training_behaviour')
TB = HIST[(HIST.model == 'gan') & (HIST.epoch > CFG['epochs'] - 5)].groupby(['dataset', 'seed'])[['L_D', 'L_adv', 'D_real_prob', 'D_fake_prob', 'D_acc']].mean().reset_index()
atomic_csv(TB, os.path.join(TAB_DIR, 'T_discriminator_last5_epochs.csv')); print(TB.round(4).to_string(index=False))

# ======================================================================
# Notebook code cell 26 of 27 (execution count: 27)
# ======================================================================
def fmt(m, s, nd=4):
    if not np.isfinite(m): return '∞'
    return f'{m:.{nd}f}' if (s is None or not np.isfinite(s)) else f'{m:.{nd}f} ± {s:.{nd}f}'
ss = SEED_STATS
def get(flag, cfgk, metric):
    r = ss[(ss.dataset == flag) & (ss.config == cfgk) & (ss.metric == metric)]
    return (float(r['mean'].iloc[0]), float(r['sd'].iloc[0]) if pd.notna(r['sd'].iloc[0]) else None) if len(r) else (np.nan, None)
main_rows = []
for flag in DATASETS:
    for cfgk in SCI['configs']:
        row = dict(dataset=DNAME[flag], config=cfgk)
        for m in ['PSNR', 'SSIM', 'Entropy', 'Corr_H', 'Corr_V', 'Corr_D', 'NPCR', 'UACI', 'u_changed_pct']:
            mu, sd = get(flag, cfgk, m); row[m] = fmt(mu, sd, 2 if m in ('NPCR', 'UACI', 'u_changed_pct') else 4) if np.isfinite(mu) or m == 'PSNR' else '–'
        main_rows.append(row)
MAIN_TABLE = pd.DataFrame(main_rows); atomic_csv(MAIN_TABLE, os.path.join(TAB_DIR, 'T_main_results_mean_sd.csv'))
try:
    _md = MAIN_TABLE.to_markdown(index=False)
except ImportError:
    _md = MAIN_TABLE.to_string(index=False)
atomic_write_bytes(os.path.join(TAB_DIR, 'T_main_results_mean_sd.md'), _md.encode())
print(MAIN_TABLE.to_string(index=False))

DS_COL = {'breastmnist': '#1f4e79', 'pneumoniamnist': '#7fa7c9', 'dermamnist': '#c55a11'}
# F06: PSNR/SSIM M04 vs M06 per seed (points) with mean
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for k, m in enumerate(['PSNR', 'SSIM', 'u_changed_pct']):
    for j, flag in enumerate(DATASETS):
        for o, key, col in ((-0.17, 'M04', CA), (0.17, 'M06', CN)):
            v = per_seed[(per_seed.dataset == flag) & (per_seed.config == key)].sort_values('seed')[m].values
            ax[k].bar(j + o, v.mean(), 0.32, color=col, alpha=0.85, label=key if j == 0 else None)
            ax[k].scatter(np.full(len(v), j + o), v, s=9, color='k', zorder=3)
        a = per_seed[(per_seed.dataset == flag) & (per_seed.config == 'M04')].sort_values('seed')[m].values
        b = per_seed[(per_seed.dataset == flag) & (per_seed.config == 'M06')].sort_values('seed')[m].values
        for x1, x2 in zip(a, b): ax[k].plot([j - 0.17, j + 0.17], [x1, x2], color='k', lw=0.4, alpha=0.6)
    ax[k].set_xticks(range(len(DATASETS))); ax[k].set_xticklabels([DNAME[f].replace('MNIST', '') for f in DATASETS])
ax[0].set_ylabel('Test PSNR (dB)'); ax[1].set_ylabel('Test SSIM'); ax[2].set_ylabel('Pairs with changed u (%)'); ax[0].legend(fontsize=6)
ax[2].set_ylim(min(80, per_seed.u_changed_pct.min() - 2), 101)
fig.suptitle('M04 (with adversarial loss) vs M06 (without): bars = mean, points = seeds, lines pair the same seed', fontsize=7.5); fig.tight_layout(pad=0.4)
savefig(fig, 'F06_M04_vs_M06_seeds')
# F07: NPCR of all configurations (mean over seeds, seed points) + absorption relation
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.7, 1]))
for i, flag in enumerate(DATASETS):
    for c_i, cfgk in enumerate(SCI['configs']):
        v = RESULTS[(RESULTS.dataset == flag) & (RESULTS.config == cfgk)].NPCR.values.astype(float)
        ax[0].bar(c_i + (i - 1) * 0.27, v.mean(), 0.27, color=DS_COL[flag], label=DNAME[flag] if c_i == 0 else None)
        if len(v) > 1: ax[0].scatter(np.full(len(v), c_i + (i - 1) * 0.27), v, s=4, color='k', zorder=3)
ax[0].axhline(100 * (1 - 1/256), ls='--', color='k', lw=0.7); ax[0].set_xticks(range(7)); ax[0].set_xticklabels(SCI['configs']); ax[0].set_ylabel('NPCR (%)'); ax[0].set_ylim(0, 118); ax[0].legend(ncol=3, fontsize=6, loc='upper left')
xx = np.linspace(min(80, ABSORB.u_changed_pct.min() - 2), 100.5, 10); ax[1].plot(xx, xx * (1 - 1/256), color='0.6', lw=0.8)
for _, r in ABSORB.iterrows(): ax[1].plot(r.u_changed_pct, r.NPCR, 'o' if r.config == 'M04' else 's', color=DS_COL[r.dataset], mfc=DS_COL[r.dataset] if r.config == 'M04' else 'white', ms=4.5)
ax[1].set_xlabel('Pairs with changed u (%)'); ax[1].set_ylabel('NPCR (%)'); ax[1].set_title('● M04  ○ M06; line = share × 99.61 %', fontsize=7)
fig.tight_layout(pad=0.4); savefig(fig, 'F07_npcr_and_absorption')
# F08: weight sensitivity
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for flag in DATASETS:
    for tag, ls in (('gan', '-'), ('gan_noadv', '--')):
        for k, (exp, col_name, lab) in enumerate((('A_decoder_perturbed', 'PSNR', 'PSNR, decoder perturbed (dB)'), ('B_encoder_perturbed', 'PSNR', 'PSNR, encoder perturbed (dB)'),
                                                  ('B_encoder_perturbed', 'NPCR_vs_reference', 'NPCR vs reference cipher (%)'))):
            g = SENS[(SENS.dataset == flag) & (SENS.model == tag) & (SENS.experiment == exp)].groupby('eps')[col_name]
            m = g.mean(); x = np.where(m.index == 0, 1e-5, m.index)
            ax[k].plot(x, m.values, ls, marker='o', ms=2.5, color=DS_COL[flag], lw=1, label=f'{DNAME[flag]} ({"M04" if tag == "gan" else "M06"})')
            ax[k].set_xscale('log'); ax[k].set_ylabel(lab); ax[k].set_xlabel('Relative perturbation ε (0 at left)')
ax[0].legend(fontsize=5); fig.suptitle('Sensitivity of reconstruction and stored image to model-weight perturbation (mean over training and perturbation seeds)', fontsize=7.5)
fig.tight_layout(pad=0.4); savefig(fig, 'F08_weight_sensitivity')
# F09: classifier
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
for k, m in enumerate(['balanced_accuracy', 'auc']):
    for j, flag in enumerate(DATASETS):
        sub = CLF[CLF.dataset == flag]
        for o, name, col in ((-0.3, 'original', 'k'), (-0.1, 'M05', '#555555'), (0.1, 'M04', CA), (0.3, 'M06', CN)):
            v = sub[sub.input == name][m].values.astype(float)
            ax[k].bar(j + o, v.mean(), 0.18, color=col, label=name if j == 0 else None)
            if len(v) > 1: ax[k].scatter(np.full(len(v), j + o), v, s=5, color='w', edgecolor='k', lw=0.4, zorder=3)
    ax[k].set_xticks(range(len(DATASETS))); ax[k].set_xticklabels([DNAME[f] for f in DATASETS]); ax[k].set_ylabel({'balanced_accuracy': 'Balanced accuracy', 'auc': 'AUC'}[m]); ax[k].set_ylim(0, 1.05)
ax[0].legend(fontsize=6, ncol=4, loc='upper left'); fig.suptitle('Frozen classifier (trained on original images) evaluated on original and reconstructed test images', fontsize=7.5)
fig.tight_layout(pad=0.4); savefig(fig, 'F09_downstream_classification')
# F10: timing
tt = TIMING[TIMING.ms_per_image_mean.notna()]
order = ['H2D transfer', 'Normalise + G_E', 'Quantisation', 'Logistic diffusion (3 rounds)', 'CCM permutation (3 rounds)', 'Inverse chaotic stage', 'G_D + rescale', 'D2H transfer',
         'End-to-end encryption (host to host)', 'End-to-end decryption (host to host)', 'M05 end-to-end encryption (no GAN)', 'M05 end-to-end decryption (no GAN)']
fig, ax = plt.subplots(figsize=(7.2, 2.8))
for i, flag in enumerate(DATASETS):
    sub = tt[tt.dataset == flag].set_index('stage').reindex(order)
    ax.barh(np.arange(len(order)) + (i - 1) * 0.27, sub.ms_per_image_mean, 0.27, xerr=sub.ms_per_image_sd, color=DS_COL[flag], label=DNAME[flag], error_kw=dict(lw=0.6))
ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=6.5); ax.invert_yaxis(); ax.set_xlabel('Time per image (ms), mean ± SD over repeats'); ax.legend(fontsize=6)
fig.tight_layout(pad=0.4); savefig(fig, 'F10_timing_stagewise')
print('figures:', sorted(os.listdir(FIG_DIR)))

# ======================================================================
# Notebook code cell 27 of 27 (execution count: 28)
# ======================================================================
ZIP_INCLUDE_RESUME_CHECKPOINTS = False
expected = []
for seed in CFG['seeds']:
    for flag in DATASETS:
        for tag in TRAIN_TAGS:
            expected += [os.path.join(run_dir(flag, seed, tag), 'best_weights.pt'), os.path.join(run_dir(flag, seed, tag), 'COMPLETE.json'),
                         os.path.join(SUB['histories'], f'{flag}_seed{seed}_{tag}.csv')]
        for key in SCI['configs']:
            if key == 'M05': continue
            expected += [os.path.join(SUB['metrics'], 'per_image', f'{flag}_seed{seed}_{key}.csv'), os.path.join(SUB['metrics'], 'per_pair', f'{flag}_seed{seed}_{key}.csv')]
for flag in DATASETS:
    expected += [os.path.join(SUB['metrics'], 'per_image', f'{flag}_seedNA_M05.csv'), os.path.join(SUB['arrays'], f'stage_trace_{flag}_seed{CFG["seeds"][0]}.npz'),
                 os.path.join(SUB['classifier'], flag, 'COMPLETE.json')]
expected += [os.path.join(SUB['metrics'], 'all_results_per_seed.csv'), os.path.join(SUB['analysis'], 'seed_statistics.csv'),
             os.path.join(SUB['analysis'], 'paired_seed_differences.csv'), os.path.join(SUB['sensitivity'], 'weight_sensitivity_all.csv'),
             cross_p, TIMING_P, CLF_P, os.path.join(TAB_DIR, 'T_main_results_mean_sd.csv')]
missing = [p for p in expected if not os.path.exists(p)]
assert not missing, f'missing files: {missing[:5]} ... ({len(missing)})'
VER = []
for seed in CFG['seeds']:
    for flag in DATASETS:
        for tag in TRAIN_TAGS:
            info = json.load(open(os.path.join(run_dir(flag, seed, tag), 'COMPLETE.json')))
            G_E, G_D, be = load_models(flag, seed, tag)
            assert info['epochs_completed'] == CFG['epochs'] and be == info['best_epoch']
            VER.append(dict(dataset=flag, seed=seed, model=tag, epochs=info['epochs_completed'], best_epoch=be, checkpoint_loads=True))
flag0, seed0 = DATASETS[0], CFG['seeds'][0]
G_E, G_D, _ = load_models(flag0, seed0, 'gan'); pipe = Pipeline('chk', DATA[flag0]['train'].shape[1], G_E, G_D, True, True)
XH = run_batched(pipe.decrypt, run_batched(pipe.encrypt, DATA[flag0]['test']))
recomputed = _mean_finite(psnr_uint8(DATA[flag0]['test'], XH))
stored = float(RESULTS[(RESULTS.dataset == flag0) & (RESULTS.seed.astype(str) == str(seed0)) & (RESULTS.config == 'M04')].PSNR.iloc[0])
assert abs(recomputed - stored) < 1e-3, f'recomputed PSNR {recomputed} differs from stored {stored}'
log(f'Recomputed M04 PSNR from checkpoint ({flag0}, seed {seed0}): {recomputed:.4f} dB = stored {stored:.4f} dB')
atomic_csv(pd.DataFrame(VER), os.path.join(SUB['logs'], 'verification_runs.csv'))

stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S'); ZIP_PATH = os.path.join(ARCHIVE_DIR, f'{EXP_ID}_{stamp}.zip')
local_zip = ('/content/' if IN_COLAB else os.path.abspath('.') + '/') + os.path.basename(ZIP_PATH)
with zipfile.ZipFile(local_zip, 'w', zipfile.ZIP_DEFLATED) as z:
    for dp, _, fns in os.walk(RUN_DIR):
        for fn in fns:
            if fn.endswith('.tmp'): continue
            if not ZIP_INCLUDE_RESUME_CHECKPOINTS and fn in ('last.pt', 'last_prev.pt'): continue
            fp = os.path.join(dp, fn); z.write(fp, os.path.join(EXP_ID, os.path.relpath(fp, RUN_DIR)))
with zipfile.ZipFile(local_zip) as z:
    bad = z.testzip(); names = z.namelist()
assert bad is None, f'corrupt member {bad}'
rel_expected = [os.path.join(EXP_ID, os.path.relpath(p, RUN_DIR)) for p in expected]
assert all(r in names for r in rel_expected), 'archive misses expected files'
shutil.copy(local_zip, ZIP_PATH)
with zipfile.ZipFile(ZIP_PATH) as z: assert z.testzip() is None and len(z.namelist()) == len(names)
manifest = dict(exp_id=EXP_ID, fingerprint=FINGERPRINT, zip=ZIP_PATH, n_files=len(names), size_mb=round(os.path.getsize(ZIP_PATH) / 1e6, 1),
                runs_verified=len(VER), epochs_per_run=CFG['epochs'], recomputed_psnr_check=dict(dataset=flag0, seed=seed0, recomputed=recomputed, stored=stored),
                created=datetime.datetime.now().isoformat())
atomic_json(os.path.join(SUB['logs'], f'archive_manifest_{stamp}.json'), manifest)
print(json.dumps(manifest, indent=1))
print('\nVERIFIED. Archive saved' + (' on Google Drive' if RUN_MODE == 'final' else ' (smoke-test folder)') + ':', ZIP_PATH)
if IN_COLAB:
    print("To download it to this computer, run:\n    from google.colab import files; files.download('" + local_zip + "')")
