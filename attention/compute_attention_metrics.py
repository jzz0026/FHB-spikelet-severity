import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
"""
Fig 6 (Part B) — self-attention focus metrics, recomputed with a common, human-annotated reference.

Design (fixes the issues of RFDETR_Attention_GradCAM_Log_2/generate_main_attention_mechanism.py):
  * Images: the 74 validation images (704x704, held out from training), from $FHB_ATTENTION_VALID.
  * Masks are the SAME for every model and come from human labels:
      spike  = main_spike polygon (class 1)
      core   = union of spikelet/infected boxes (class 2/0) inside the spike polygon
      gap    = spike \\ core          background = outside spike polygon
  * Models: 8 detectors with self-attention
      RF-DETR Nano/Small/Medium/Large  (DINOv2 global blocks 3,6,9; native grid 24/32/36/44)
      RT-DETR-L (AIFI, 22x22), YOLOv10x (PSA, 22x22), YOLO11x and YOLO11l (C2PSA, 22x22)
  * Attention map per image: rows of the head-averaged attention matrix for query tokens inside the
    spike polygon, self-attention (diagonal) removed and rows renormalised, averaged over queries and
    over attention layers; then bilinearly upsampled to 704x704 pixels and normalised to sum 1.
    All metrics are computed on this common pixel grid.
  * Metrics:  Focus SNR = mean density(core) / mean density(gap)
              Gini      = Gini coefficient of pixel attention inside the spike polygon
              Spike enrichment = (attention mass inside spike) / (spike area fraction)
  * Control: RF-DETR Large map area-averaged to 22x22 before upsampling (same grid as baselines).

Outputs (FHB_RESULTS):
  FigS2_val74_attention_metrics_per_image.csv
  FigS2_val74_attention_maps.npz            (native-grid maps, for Part A rendering)
"""
import math
import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from ultralytics import YOLO, RTDETR
from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium, RFDETRLarge

WS = C.DATA
DATA = C.ATTENTION_VALID   # main spike as a polygon; see config.py
OUT = C.RESULTS
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
S = 704
MEANS, STDS = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

RFDETR_MODELS = [
    ("RF-DETR Nano", RFDETRNano, C.weights_path("rfdetr_nano", 0)),
    ("RF-DETR Small", RFDETRSmall, C.weights_path("rfdetr_small", 0)),
    ("RF-DETR Medium", RFDETRMedium, C.weights_path("rfdetr_medium", 0)),
    ("RF-DETR Large", RFDETRLarge, C.weights_path("rfdetr_large", 0)),
]
ULTRA_MODELS = [
    ("RT-DETR-L", "rtdetr", C.weights_path("rtdetr_l", 0)),
    ("YOLOv10x", "psa", C.weights_path("yolov10x", 0)),
    ("YOLO11l", "c2psa", C.weights_path("yolo11l", 0)),
    ("YOLO12l", "a2", C.weights_path("yolo12l", 0)),
    ("YOLO26l", "c2psa", C.weights_path("yolo26l", 0)),
    ("YOLO11x", "c2psa", C.weights_path("yolo11x", 0)),
    ("YOLO12x", "a2", C.weights_path("yolo12x", 0)),
    ("YOLO26x", "c2psa", C.weights_path("yolo26x", 0)),
    ("YOLO11s", "c2psa", C.weights_path("yolo11s", 0)),
]


# ---------------------------------------------------------------- annotations / masks
def load_annotation(lbl_path):
    poly, boxes = None, []
    for line in open(lbl_path):
        v = line.split()
        c, xs = int(v[0]), np.array(v[1:], float)
        if c == 1:
            if len(xs) > 4:
                poly = (xs.reshape(-1, 2) * S).astype(np.int32)
            else:  # box form fallback
                cx, cy, w, h = xs * S
                poly = np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                                 [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], np.int32)
        else:
            boxes.append((c, *(xs[:4] * S)))
    spike = np.zeros((S, S), np.uint8)
    cv2.fillPoly(spike, [poly], 1)
    core = np.zeros((S, S), np.uint8)
    for c, cx, cy, w, h in boxes:
        x1, y1, x2, y2 = [int(round(t)) for t in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)]
        core[max(0, y1):y2, max(0, x1):x2] = 1
    spike = spike.astype(bool)
    core = core.astype(bool) & spike
    n_inf = sum(1 for b in boxes if b[0] == 0)
    return spike, core, poly, boxes, n_inf


def query_tokens(spike, g):
    cov = cv2.resize(spike.astype(np.float32), (g, g), interpolation=cv2.INTER_AREA)
    q = cov.ravel() >= 0.5
    if not q.any():
        q = cov.ravel() > 0
    return np.where(q)[0]


def map_from_attn(A, q_idx, g):
    """A: (N,N) head-averaged attention over spatial tokens. Returns (g,g) map."""
    A = A.copy()
    np.fill_diagonal(A, 0.0)
    rows = A[q_idx]
    rows = rows / (rows.sum(1, keepdims=True) + 1e-12)
    return rows.mean(0).reshape(g, g)


def to_pixels(m):
    p = cv2.resize(m.astype(np.float32), (S, S), interpolation=cv2.INTER_LINEAR)
    p = np.clip(p, 0, None)
    return p / (p.sum() + 1e-12)


def gini(x):
    x = np.sort(x.astype(np.float64))
    n = len(x)
    if n == 0 or x.sum() <= 0:
        return np.nan
    i = np.arange(1, n + 1)
    return float((2 * (i * x).sum()) / (n * x.sum()) - (n + 1) / n)


def metrics(pix, spike, core):
    gap = spike & ~core
    snr = pix[core].mean() / (pix[gap].mean() + 1e-12) if gap.any() and core.any() else np.nan
    return dict(Focus_SNR=float(snr), Gini=gini(pix[spike]),
                Spike_enrichment=float(pix[spike].sum() / spike.mean()))


# ---------------------------------------------------------------- RF-DETR (DINOv2 global blocks)
class RFDETRAttn:
    def __init__(self, cls, ckpt):
        self.m = cls.from_checkpoint(str(ckpt), trust_checkpoint=True, device=str(DEV))
        self.res = self.m.model.resolution
        self.net = self.m.model.model.to(DEV).eval()
        enc = self.net.backbone[0].encoder.encoder
        self.nw = enc.config.num_windows
        layers = enc.encoder.layer
        self.blocks = [i for i in range(len(layers)) if i not in enc.config.window_block_indexes]
        self.patch = 16
        self.g = self.res // self.patch
        self.q, self.k = {}, {}
        for b in self.blocks:
            a = layers[b].attention.attention
            a.query.register_forward_hook(lambda m, i, o, b=b, a=a: self.q.__setitem__(b, a.transpose_for_scores(o.detach())))
            a.key.register_forward_hook(lambda m, i, o, b=b, a=a: self.k.__setitem__(b, a.transpose_for_scores(o.detach())))

    def unwindow(self, x):  # (heads, nw*nw, win*win, d) -> (heads, g*g, d)
        h, nwin, wt, d = x.shape
        w = int(math.isqrt(wt))
        x = x.view(h, self.nw, self.nw, w, w, d).permute(0, 1, 3, 2, 4, 5).contiguous()
        return x.view(h, self.g * self.g, d)

    @torch.no_grad()
    def attn_matrices(self, img_rgb):
        im = cv2.resize(img_rgb, (self.res, self.res), interpolation=cv2.INTER_LINEAR)
        t = TF.normalize(torch.from_numpy(im).permute(2, 0, 1).float().to(DEV) / 255.0, MEANS, STDS)[None]
        self.q.clear(); self.k.clear()
        self.net.backbone[0].encoder(t)
        win = self.g // self.nw
        mats = []
        for b in self.blocks:
            q, k = self.q[b], self.k[b]  # (1, heads, seq, d) ; seq = nw*nw*(R + win*win) in global blocks
            q, k = q[0], k[0]
            h, seq, d = q.shape
            per = seq // (self.nw ** 2)
            n_extra = per - win * win          # cls/register tokens per window
            assert n_extra >= 0 and per * self.nw ** 2 == seq, (seq, per, win)
            qs = self.unwindow(q.view(h, self.nw ** 2, per, d)[:, :, n_extra:, :])
            ks = self.unwindow(k.view(h, self.nw ** 2, per, d)[:, :, n_extra:, :])
            kx = k.view(h, self.nw ** 2, per, d)[:, :, :n_extra, :].reshape(h, -1, d)
            kall = torch.cat([ks, kx], 1)
            p = F.softmax(qs @ kall.transpose(-1, -2) / math.sqrt(d), -1)[:, :, : self.g * self.g]
            mats.append(p.mean(0).float().cpu().numpy())
        return mats, self.g


# ---------------------------------------------------------------- Ultralytics (P5 attention)
class UltraAttn:
    def __init__(self, kind, ckpt):
        self.kind = kind
        self.model = (RTDETR if kind == "rtdetr" else YOLO)(str(ckpt)).model.float().to(DEV).eval()
        self.mats = []
        layers = self.model.model
        if kind == "rtdetr":
            mod = layers[11]
            def hook(m, inp, out):
                x = inp[0]
                B, C, H, W = x.shape
                src = x.flatten(2).permute(0, 2, 1)
                pos = m.build_2d_sincos_position_embedding(W, H, C, like=x).to(x.dtype)
                if pos.dim() == 4:
                    pos = pos.flatten(2).permute(0, 2, 1)
                qk = src + pos
                _, w = m.ma(qk, qk, src, need_weights=True, average_attn_weights=True)
                self.mats.append(w[0].float().cpu().numpy())
            mod.register_forward_hook(hook)
        elif kind == "a2":
            # Manuscript_6, YOLO12: area-attention blocks of layer 8 (A2C2f, area = 1, i.e. global attention over the
            # stride-32 map, 22 x 22 tokens at 704 px; the stride-16 blocks of layer 6 use 4 areas and are not used)
            a2 = layers[8]
            assert type(a2).__name__ == "A2C2f"
            for seq in a2.m:
                for blk in seq:
                    a = blk.attn
                    assert a.area == 1
                    def hook(m, inp, out, a=a):
                        x = inp[0]
                        B, C, H, W = x.shape
                        qkv = a.qkv(x).flatten(2).transpose(1, 2)
                        q, k, _ = (qkv.view(B, H * W, a.num_heads, a.head_dim * 3).permute(0, 2, 3, 1)
                                   .split([a.head_dim, a.head_dim, a.head_dim], dim=2))
                        w = ((q * (a.head_dim ** -0.5)).transpose(-2, -1) @ k).softmax(-1)
                        self.mats.append(w[0].mean(0).float().cpu().numpy())
                    a.register_forward_hook(hook)
        else:
            i10 = [i for i, l in enumerate(layers) if type(l).__name__ in ("PSA", "C2PSA")]
            assert i10 == [10], i10   # YOLOv10 (PSA), YOLO11 and YOLO26 (C2PSA): layer 10
            attns = [layers[10].attn] if kind == "psa" else [blk.attn for blk in layers[10].m]
            for a in attns:
                def hook(m, inp, out, a=a):
                    x = inp[0]
                    B, C, H, W = x.shape
                    qkv = a.qkv(x)
                    q, k, _ = qkv.view(B, a.num_heads, a.key_dim * 2 + a.head_dim, H * W).split(
                        [a.key_dim, a.key_dim, a.head_dim], dim=2)
                    w = ((q.transpose(-2, -1) @ k) * a.scale).softmax(-1)
                    self.mats.append(w[0].mean(0).float().cpu().numpy())
                a.register_forward_hook(hook)

    @torch.no_grad()
    def attn_matrices(self, img_rgb):
        t = torch.from_numpy(img_rgb).permute(2, 0, 1).float().to(DEV)[None] / 255.0
        self.mats = []
        self.model(t)
        g = int(math.isqrt(self.mats[0].shape[0]))
        return list(self.mats), g


# ---------------------------------------------------------------- main
def sanity_self_peak(A, g):
    """Fraction of query tokens whose strongest key lies within 1 token of itself (layout check)."""
    am = A.argmax(1)
    qi = np.arange(len(am))
    dr = np.abs(am // g - qi // g); dc = np.abs(am % g - qi % g)
    return float(((dr <= 1) & (dc <= 1)).mean())


def main():
    imgs = sorted(glob.glob(str(DATA / "images/*.jpg")))
    ann = {}
    for f in imgs:
        stem = Path(f).stem
        ann[stem] = load_annotation(DATA / "labels" / f"{stem}.txt")
    print(f"{len(imgs)} images")

    rows, maps = [], {}
    specs = [(n, "rfdetr", (c, p)) for n, c, p in RFDETR_MODELS] + [(n, "ultra", (k, p)) for n, k, p in ULTRA_MODELS]
    for name, fam, args in specs:
        model = RFDETRAttn(*args) if fam == "rfdetr" else UltraAttn(*args)
        checks = []
        for f in imgs:
            stem = Path(f).stem
            spike, core, poly, boxes, n_inf = ann[stem]
            img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
            mats, g = model.attn_matrices(img)
            q_idx = query_tokens(spike, g)
            m = np.mean([map_from_attn(A, q_idx, g) for A in mats], axis=0)
            checks.append(np.mean([sanity_self_peak(A, g) for A in mats]))
            maps[f"{name}|{stem}"] = m.astype(np.float32)
            r = dict(Model=name, Image=stem, Grid=g, N_query=len(q_idx), N_spikelets=len(boxes), N_infected=n_inf,
                     **metrics(to_pixels(m), spike, core))
            if name == "RF-DETR Large":
                m22 = cv2.resize(m, (22, 22), interpolation=cv2.INTER_AREA)
                c = metrics(to_pixels(m22), spike, core)
                r.update({f"{k}_at22": v for k, v in c.items()})
            rows.append(r)
        print(f"{name:15s} grid {g}x{g}  layers {len(mats)}  self/neighbour-peak {np.mean(checks):.2f}  "
              f"SNR {np.mean([x['Focus_SNR'] for x in rows if x['Model']==name]):.2f}")
        del model
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "FigS2_val74_attention_metrics_per_image.csv", index=False)
    np.savez_compressed(OUT / "FigS2_val74_attention_maps.npz", **maps)
    print(df.groupby("Model", sort=False)[["Grid", "Focus_SNR", "Gini", "Spike_enrichment"]].median().round(3))


if __name__ == "__main__":
    main()
