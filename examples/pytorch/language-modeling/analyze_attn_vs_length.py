#!/usr/bin/env python3
"""PAT-310 (reviewer duAq) exp1: attention at the last prompt token vs context length (CPU only).

Inputs: probe_qwab_bias_off.py outputs <name>_L<L>_front500.json for
  A = QWAB_s{s}_on, B = QWAB_s{s}_off (bias zeroed at inference), C = PaTH_s{s}_path, s in 42/43/44, L in 512/2048/4096.
Paper protocol (evidence first: both supporting passages start at token 3). Per sample, metrics are averaged over
24 layers x 16 heads (and, for the per-layer figure, over heads only):
  ev      attention on the supporting sentences (both passages)
  rank    rank of the best supporting key among context keys at position >= 4 (log10 reported)
  hit32   Hit@32 of that key
  pre4 / pre512 / last512 / mid = 1 - pre512 - last512 (L >= 1024)   distance-binned mass
  entropy attention entropy (nats)
  f1      teacher-forced answer F1 on the same samples
Std over seeds, divisor 3.
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(sys.argv[1] if len(sys.argv) > 1 else "/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/lenexp")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/lenexp_summary")
OUT.mkdir(parents=True, exist_ok=True)
SEEDS, LENS = (42, 43, 44), (512, 2048, 4096)
COND = {"A: QWAB on": "QWAB_s{s}_on", "B: QWAB off": "QWAB_s{s}_off", "C: PaTH": "PaTH_s{s}_path"}
COLOR = {"A: QWAB on": "#1f6fb4", "B: QWAB off": "#3bbbe8", "C: PaTH": "black"}


def sample_metrics(r, L):
    Lr = {k: np.array(v) for k, v in r["layers"].items()}        # each [24, 16]
    m = dict(ev=Lr["ev_all"], pre4=Lr["pre4"], pre512=Lr["pre512"], last512=Lr["last512"], entropy=Lr["entropy"])
    if L >= 1024:
        m["mid"] = 1.0 - Lr["pre512"] - Lr["last512"]
    if "rank_np4_all" in Lr:
        m["log10rank"] = np.log10(Lr["rank_np4_all"]); m["hit32"] = Lr["hit32_np4_all"]
    return m, 100 * r["f1"]


rows = {}      # (cond, L, metric) -> [seed means]
layer = {}     # (cond, L, metric) -> [seed per-layer means]
n_used = {}
for L in LENS:
    data = {}
    for c, pat in COND.items():
        for s in SEEDS:
            f = D / f"{pat.format(s=s)}_L{L}_front500.json"
            data[(c, s)] = {x["idx"]: x for x in json.loads(f.read_text())["recs"]} if f.exists() else None
    if any(v is None for v in data.values()):
        print(f"L{L}: incomplete", [k for k, v in data.items() if v is None]); continue
    common = sorted(set.intersection(*[set(v) for v in data.values()]))
    n_used[L] = len(common)
    for (c, s), recs in data.items():
        acc, accl, f1s = {}, {}, []
        for i in common:
            m, f1 = sample_metrics(recs[i], L)
            f1s.append(f1)
            for k, v in m.items():
                acc.setdefault(k, []).append(v.mean()); accl.setdefault(k, []).append(v.mean(1))
        rows.setdefault((c, L, "f1"), []).append(np.mean(f1s))
        for k in acc:
            rows.setdefault((c, L, k), []).append(np.mean(acc[k]))
            layer.setdefault((c, L, k), []).append(np.mean(accl[k], 0))

PCT = {"ev", "pre4", "pre512", "last512", "mid", "hit32"}
NAMES = [("f1", "F1"), ("ev", "Supporting-evidence mass (%)"), ("log10rank", "log10 rank of best evidence key"),
         ("hit32", "Evidence Hit@32 (%)"), ("entropy", "Attention entropy (nats)"), ("pre4", "First-4 mass (%)"),
         ("pre512", "First-512 mass (%)"), ("mid", "Middle mass (%)"), ("last512", "Last-512 mass (%)")]
lines = ["# Exp1: last-prompt-token attention vs context length (GPT-2 medium, HotpotQA-Long, paper protocol)", "",
         f"Samples per length (paired across all runs): {n_used}. Mean ± std over seeds 42–44 (divisor 3); "
         "attention metrics averaged over 24 layers × 16 heads. Evidence sits at the start of the context (token 3).", ""]
for k, nm in NAMES:
    lines += [f"## {nm}", "", "| Condition | " + " | ".join(f"L={L}" for L in LENS) + " |", "|---|" + "---|" * len(LENS)]
    for c in COND:
        cells = []
        for L in LENS:
            v = rows.get((c, L, k))
            if v is None: cells.append("—"); continue
            v = np.array(v) * (100 if k in PCT else 1)
            cells.append(f"{v.mean():.2f} ± {v.std():.2f}")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    # paired seed differences
    for a, b in (("A: QWAB on", "B: QWAB off"), ("B: QWAB off", "C: PaTH")):
        cells = []
        for L in LENS:
            va, vb = rows.get((a, L, k)), rows.get((b, L, k))
            if va is None or vb is None: cells.append("—"); continue
            d = (np.array(va) - np.array(vb)) * (100 if k in PCT else 1)
            cells.append(f"{d.mean():+.2f} ± {d.std():.2f}")
        lines.append(f"| {a[:1]} − {b[:1]} | " + " | ".join(cells) + " |")
    lines.append("")
(OUT / "summary.md").write_text("\n".join(lines))
print("\n".join(lines))

# figure 1: metrics vs length
ks = [("f1", "F1"), ("ev", "Evidence mass (%)"), ("log10rank", "log10 evidence rank"), ("entropy", "Entropy (nats)"),
      ("pre512", "First-512 mass (%)"), ("last512", "Last-512 mass (%)")]
fig, axs = plt.subplots(2, 3, figsize=(12, 6.5))
for ax, (k, nm) in zip(axs.ravel(), ks):
    for c in COND:
        Ls = [L for L in LENS if (c, L, k) in rows]
        mu = [np.mean(rows[(c, L, k)]) * (100 if k in PCT else 1) for L in Ls]
        sd = [np.std(rows[(c, L, k)]) * (100 if k in PCT else 1) for L in Ls]
        ax.errorbar(range(len(Ls)), mu, yerr=sd, label=c, color=COLOR[c], marker="o", capsize=3,
                    ls="--" if c.startswith("C") else "-")
    ax.set_xticks(range(len(LENS))); ax.set_xticklabels([f"L{L}" for L in LENS]); ax.set_title(nm); ax.grid(alpha=0.3)
axs[0, 0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "attn_vs_length.png", dpi=200); fig.savefig(OUT / "attn_vs_length.pdf")

# figure 2: per-layer evidence mass and entropy at each length
fig, axs = plt.subplots(2, len(LENS), figsize=(4.2 * len(LENS), 6.5), sharey="row")
for j, L in enumerate(LENS):
    for i, (k, nm) in enumerate((("ev", "Evidence mass (%)"), ("entropy", "Entropy (nats)"))):
        ax = axs[i, j]
        for c in COND:
            if (c, L, k) not in layer: continue
            v = np.array(layer[(c, L, k)]) * (100 if k in PCT else 1)
            ax.plot(v.mean(0), label=c, color=COLOR[c], ls="--" if c.startswith("C") else "-")
            ax.fill_between(range(v.shape[1]), v.mean(0) - v.std(0), v.mean(0) + v.std(0), color=COLOR[c], alpha=0.15)
        ax.set_title(f"L{L}: {nm}"); ax.set_xlabel("layer"); ax.grid(alpha=0.3)
axs[0, 0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "per_layer_ev_entropy.png", dpi=200); fig.savefig(OUT / "per_layer_ev_entropy.pdf")
print("figures written to", OUT)
