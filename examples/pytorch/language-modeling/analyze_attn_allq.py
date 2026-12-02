#!/usr/bin/env python3
"""PAT-310 (reviewer duAq): compare attention at every query position, QWAB vs PaTH (CPU only).

Inputs: probe_attn_allq.py outputs allq/<run>_L4096.npz/.json for A = QWAB_s{s}_on, B = QWAB_s{s}_off, C = PaTH_s{s}_path.
Per sample and layer we have, for every query position i: pre4, pre512, ev, local64, entropy, dist (head-averaged), and
a 64x64 block map. Analyses:
  1. Region means of each metric: queries in the evidence block, in the rest of the context, and in the question/answer
     prompt (after the context), per layer group (0-7, 8-15, 16-23); A, B, C and paired seed differences.
  2. Curves vs query position (64-token bins), layers averaged and per layer group.
  3. Block-level total variation between models per query bin: TV(i) = 0.5 * sum_kbin |P_X(i, kbin) - P_C(i, kbin)|,
     and mean difference maps (B - C, A - B).
Std over seeds (divisor 3).
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(sys.argv[1] if len(sys.argv) > 1 else "/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/allq")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/allq_summary")
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (42, 43, 44)
COND = {"A": "QWAB_s{s}_on", "B": "QWAB_s{s}_off", "C": "PaTH_s{s}_path"}
LAB = {"A": "QWAB (bias on)", "B": "QWAB (bias off)", "C": "PaTH"}
COL = {"A": "#1f6fb4", "B": "#3bbbe8", "C": "black"}
MET = ["pre4", "pre512", "ev", "local64", "entropy", "dist"]
PCT = {"pre4", "pre512", "ev", "local64"}
GROUPS = {"layers 0-7": slice(0, 8), "layers 8-15": slice(8, 16), "layers 16-23": slice(16, 24), "all layers": slice(0, 24)}

runs = {}
for c, pat in COND.items():
    for s in SEEDS:
        f = D / f"{pat.format(s=s)}_L4096.npz"
        if not f.exists():
            sys.exit(f"missing {f}")
        z = np.load(f); m = json.loads(f.with_suffix(".json").read_text())["meta"]
        runs[(c, s)] = ({k: z[k].astype(np.float32) for k in z.files}, m)
ids0 = [x["idx"] for x in runs[("A", 42)][1]]
for k, (_, m) in runs.items():
    assert [x["idx"] for x in m] == ids0, k
meta = runs[("A", 42)][1]
N = len(meta); L = runs[("A", 42)][0]["pre4"].shape[-1]

# region masks per sample over query positions
reg = {"evidence block": np.zeros((N, L), bool), "rest of context": np.zeros((N, L), bool), "question + answer prompt": np.zeros((N, L), bool)}
for n, x in enumerate(meta):
    c0, c1 = x["ctx"]; e1 = max(e for _, e in x["ev_spans"])
    reg["evidence block"][n, c0:e1] = True
    reg["rest of context"][n, e1:c1] = True
    reg["question + answer prompt"][n, c1:x["r"] + 1] = True

lines = ["# Attention at every query position: QWAB vs PaTH (GPT-2 medium, HotpotQA-Long L4096, paper protocol)", "",
         f"{N} fixed samples, seeds 42–44, head-averaged; mean ± std over seeds (divisor 3). "
         "A = QWAB bias on, B = QWAB bias off at inference, C = PaTH (same pretrained init for s43/s44).", ""]


def region_mean(arr, mask, lg):
    # arr [N, layers, L]; mask [N, L]
    a = arr[:, lg, :]                                     # [N, l, L]
    w = mask[:, None, :].repeat(a.shape[1], 1)
    return np.nanmean(np.where(w, a, np.nan))


for k in MET:
    sc = 100 if k in PCT else 1
    lines += [f"## {k}", "", "| Query region | Layers | QWAB (A) | PaTH (C) | **QWAB − PaTH (A − C)** | QWAB bias-off (B) | B − C | A − B |", "|---|---|---|---|---|---|---|---|"]
    for rn, mask in reg.items():
        for gn, lg in GROUPS.items():
            v = {c: np.array([region_mean(runs[(c, s)][0][k], mask, lg) for s in SEEDS]) * sc for c in COND}
            f = lambda x: f"{x.mean():.3f} ± {x.std():.3f}"
            lines.append(f"| {rn} | {gn} | {f(v['A'])} | {f(v['C'])} | **{f(v['A'] - v['C'])}** | {f(v['B'])} | {f(v['B'] - v['C'])} | {f(v['A'] - v['B'])} |")
    lines.append("")

# curves vs query position
nb = L // 64
def binned(arr, lg):
    a = np.nanmean(arr[:, lg, :], axis=1)                  # [N, L]
    a = a[:, :nb * 64].reshape(a.shape[0], nb, 64)
    return np.nanmean(np.nanmean(a, 2), 0)                 # [nb]

fig, axs = plt.subplots(len(MET), 4, figsize=(18, 3.0 * len(MET)), sharex=True)
for r, k in enumerate(MET):
    sc = 100 if k in PCT else 1
    for cidx, (gn, lg) in enumerate(GROUPS.items()):
        ax = axs[r, cidx]
        for c in COND:
            cur = np.array([binned(runs[(c, s)][0][k], lg) for s in SEEDS]) * sc
            ax.plot(np.arange(nb) * 64, cur.mean(0), color=COL[c], label=LAB[c], ls="--" if c == "C" else "-", lw=1.2)
        ax.set_title(f"{k} — {gn}", fontsize=9); ax.grid(alpha=0.3)
axs[0, 0].legend(fontsize=7)
for ax in axs[-1]: ax.set_xlabel("query position")
fig.tight_layout(); fig.savefig(OUT / "curves_by_query_position.png", dpi=150); fig.savefig(OUT / "curves_by_query_position.pdf")

# difference curves (paired by seed)
fig, axs = plt.subplots(len(MET), 1, figsize=(10, 2.6 * len(MET)), sharex=True)
for r, k in enumerate(MET):
    sc = 100 if k in PCT else 1
    ax = axs[r]
    for (x, y, col, lab) in (("A", "C", "#1f6fb4", "QWAB − PaTH"), ("B", "C", "#3bbbe8", "QWAB(bias off) − PaTH"), ("A", "B", "#e07b39", "bias on − off")):
        d = np.array([binned(runs[(x, s)][0][k], GROUPS["all layers"]) - binned(runs[(y, s)][0][k], GROUPS["all layers"]) for s in SEEDS]) * sc
        ax.plot(np.arange(nb) * 64, d.mean(0), color=col, label=lab); ax.fill_between(np.arange(nb) * 64, d.mean(0) - d.std(0), d.mean(0) + d.std(0), color=col, alpha=0.2)
    ax.axhline(0, color="k", lw=0.5); ax.set_title(f"{k}: difference vs query position (all layers)", fontsize=9); ax.grid(alpha=0.3)
axs[0].legend(fontsize=7); axs[-1].set_xlabel("query position")
fig.tight_layout(); fig.savefig(OUT / "diff_by_query_position.png", dpi=150); fig.savefig(OUT / "diff_by_query_position.pdf")

# block-level TV per query bin and difference maps
def tv(x, y):
    bx, by = runs[(x[0], x[1])][0]["blocks"], runs[(y[0], y[1])][0]["blocks"]     # [N, layers, nb, nb]
    return 0.5 * np.nansum(np.abs(bx - by), axis=-1)                                # [N, layers, nb]

lines += ["## Block-level total variation between attention distributions (64-token key bins), mean over queries and samples", "",
          "| Pair | layers 0-7 | layers 8-15 | layers 16-23 | all layers |", "|---|---|---|---|---|"]
tv_curves = {}
for (x, y, nm) in (("A", "C", "QWAB vs PaTH"), ("B", "C", "QWAB(bias off) vs PaTH"), ("A", "B", "QWAB on vs off")):
    vals = {gn: [] for gn in GROUPS}
    curv = []
    for s in SEEDS:
        t = tv((x, s), (y, s))
        for gn, lg in GROUPS.items():
            vals[gn].append(np.nanmean(t[:, lg, :]))
        curv.append(np.nanmean(t, axis=(0, 1)))
    tv_curves[nm] = np.array(curv)
    lines.append(f"| {nm} | " + " | ".join(f"{np.mean(vals[g]):.4f} ± {np.std(vals[g]):.4f}" for g in GROUPS) + " |")
lines.append("")
# seed-to-seed reference: PaTH s43 vs PaTH s44 and QWAB(off) s43 vs s44 (how different two PaTH fine-tunes are)
for c in ("C", "B"):
    t = tv((c, 43), (c, 44))
    lines.append(f"Reference, {LAB[c]} s43 vs s44 (seed-to-seed): " + ", ".join(f"{gn} {np.nanmean(t[:, lg, :]):.4f}" for gn, lg in GROUPS.items()))
lines.append("")

fig, ax = plt.subplots(figsize=(9, 3.2))
for nm, cv in tv_curves.items():
    ax.plot(np.arange(cv.shape[1]) * 64, cv.mean(0), label=nm)
for c in ("C",):
    t = tv((c, 43), (c, 44)); ax.plot(np.arange(t.shape[-1]) * 64, np.nanmean(t, axis=(0, 1)), "k:", label="PaTH s43 vs s44 (seed ref.)")
ax.set_xlabel("query position"); ax.set_ylabel("block TV"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "tv_by_query_position.png", dpi=150); fig.savefig(OUT / "tv_by_query_position.pdf")

fig, axs = plt.subplots(2, 3, figsize=(15, 9))
for r, (x, y, nm) in enumerate((("A", "C", "QWAB − PaTH"), ("B", "C", "QWAB(bias off) − PaTH"))):
    for cidx, (gn, lg) in enumerate(list(GROUPS.items())[:3]):
        d = np.mean([np.nanmean(runs[(x, s)][0]["blocks"][:, lg] - runs[(y, s)][0]["blocks"][:, lg], axis=(0, 1)) for s in SEEDS], 0)
        v = np.nanmax(np.abs(d)) or 1.0
        im = axs[r, cidx].imshow(d, cmap="RdBu_r", vmin=-v, vmax=v, origin="upper")
        axs[r, cidx].set_title(f"{nm}, {gn}", fontsize=9); axs[r, cidx].set_xlabel("key bin (x64)"); axs[r, cidx].set_ylabel("query bin (x64)")
        plt.colorbar(im, ax=axs[r, cidx], fraction=0.046)
fig.tight_layout(); fig.savefig(OUT / "block_diff_maps.png", dpi=150); fig.savefig(OUT / "block_diff_maps.pdf")

(OUT / "summary.md").write_text("\n".join(lines))
print("\n".join(lines))
