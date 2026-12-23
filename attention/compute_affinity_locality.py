import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
"""
Supplementary Fig. S2c — spikelet-to-spikelet affinity (and locality control).
The R = 48 px, spikelet-query values are plotted in Fig. S2c; the other settings are a locality check.
For each query token, its attention row is upsampled to an 88x88 grid (8 px cells); keys within R px of the
query centre are excluded; Focus SNR = mean density on core / mean density on gap among remaining spike cells,
computed per query and then averaged (median) per image.
Variants: core queries / spike queries  x  R in {0 (diag only), 48, 96} px.
Output: FigS2_val74_affinity_locality.csv
"""
import glob
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, torch.nn.functional as F
import compute_attention_metrics as M

G2, CELL = 88, 8
yy, xx = np.mgrid[0:G2, 0:G2]
cell_c = np.stack([(yy.ravel() + .5) * CELL, (xx.ravel() + .5) * CELL], 1)


def run(A, q_idx, g, spike88, core88, R):
    dev = M.DEV
    rows = torch.from_numpy(A[q_idx]).to(dev).float()
    rows = F.interpolate(rows.view(-1, 1, g, g), size=(G2, G2), mode="bilinear", align_corners=False).clamp_min(0).view(len(q_idx), -1)
    qc = np.stack([(q_idx // g + .5) * M.S / g, (q_idx % g + .5) * M.S / g], 1)
    d = torch.cdist(torch.from_numpy(qc).to(dev).float(), torch.from_numpy(cell_c).to(dev).float())
    keep = d > max(R, 0.5 * M.S / g)  # always drop the query's own token footprint
    sp = torch.from_numpy(spike88.ravel()).to(dev); co = torch.from_numpy(core88.ravel()).to(dev)
    gap = sp & ~co
    kc = keep & co; kg = keep & gap
    ok = (kc.sum(1) > 0) & (kg.sum(1) > 0)
    dc = (rows * kc).sum(1) / kc.sum(1).clamp_min(1)
    dg = (rows * kg).sum(1) / kg.sum(1).clamp_min(1)
    snr = (dc / (dg + 1e-12))[ok]
    return float(snr.median()) if len(snr) else np.nan


def main():
    imgs = sorted(glob.glob(str(M.DATA / "images/*.jpg")))
    ann = {Path(f).stem: M.load_annotation(M.DATA / "labels" / f"{Path(f).stem}.txt") for f in imgs}
    specs = [(n, "rfdetr", (c, p)) for n, c, p in M.RFDETR_MODELS] + [(n, "ultra", (k, p)) for n, k, p in M.ULTRA_MODELS]
    out = []
    for name, fam, args in specs:
        model = M.RFDETRAttn(*args) if fam == "rfdetr" else M.UltraAttn(*args)
        for f in imgs:
            stem = Path(f).stem
            spike, core, *_ = ann[stem]
            s88 = cv2.resize(spike.astype(np.float32), (G2, G2), interpolation=cv2.INTER_AREA) >= .5
            c88 = (cv2.resize(core.astype(np.float32), (G2, G2), interpolation=cv2.INTER_AREA) >= .5) & s88
            img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
            mats, g = model.attn_matrices(img)
            A = np.mean(mats, 0)
            cg = cv2.resize(core.astype(np.float32), (g, g), interpolation=cv2.INTER_AREA).ravel() >= .5
            q_core = np.where(cg)[0]
            if len(q_core) == 0:
                q_core = M.query_tokens(core, g)
            q_sp = M.query_tokens(spike, g)
            for qn, q in [("core", q_core), ("spike", q_sp)]:
                for R in (0, 48, 96):
                    out.append(dict(Model=name, Image=stem, Query=qn, R_px=R, SNR=run(A, q, g, s88, c88, R)))
        print(name, "done", flush=True)
        del model; torch.cuda.empty_cache()
    df = pd.DataFrame(out)
    df.to_csv(M.OUT / "FigS2_val74_affinity_locality.csv", index=False)
    print(df.pivot_table(index="Model", columns=["Query", "R_px"], values="SNR", aggfunc="median", sort=False).round(2))


if __name__ == "__main__":
    main()
