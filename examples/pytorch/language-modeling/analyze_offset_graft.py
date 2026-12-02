#!/usr/bin/env python3
"""PAT-310 (reviewer duAq): aggregate the 16K evidence-offset sweep and the weight-grafting runs (CPU only).

(2) offset16k/<model>_off<o>.json: QWAB_s42-44 and PaTH_s42-44 (paper Table 7 seeds), HotpotQA-Long L16384,
    1000 fixed samples, supporting block moved to start <o> context tokens in, triton path (QWAB bias not applied).
(3) graft16k/: PaTH_s{s}+QWAB_<group>.json = PaTH_s{s} with the QWAB_s{s} parameters of <group> copied in;
    QWAB_s{s}+PaTH_<group>.json = the reverse. s in {43, 44} (same pretrained init and fine-tuning data).
    Base models come from offset16k/<model>_off0.json on the same samples.
    recovered = (graft - PaTH) / (QWAB - PaTH)      for PaTH-based grafts
    retained  = (graft - PaTH) / (QWAB - PaTH)      for QWAB-based grafts (1 = nothing lost)
Std over seeds with divisor = number of seeds.
"""
import json, sys
from pathlib import Path
import numpy as np

D = Path(sys.argv[1] if len(sys.argv) > 1 else "/cl/work5/hongyu-s/tmp_pat310/qwab_offbias")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else D / "offset_graft_summary.md")
OFFS = (0, 1024, 4096, 8192, 12288)


def load(f):
    f = Path(f)
    if not f.exists(): return None
    return {r["idx"]: r for r in json.loads(f.read_text())["recs"]}


def ms(v, sign=False):
    v = np.array([x for x in v if x is not None], dtype=float)
    if len(v) == 0: return "—"
    s = "+" if sign else ""
    return f"{v.mean():{s}.2f} ± {v.std():.2f}" if len(v) > 1 else f"{v[0]:{s}.2f}"


L = ["# 16K evidence-offset sweep and weight grafting (GPT-2 medium, HotpotQA-Long L16384, triton path = QWAB bias not applied)", ""]
# ---------------- (2) offsets ----------------
runs = {(m, s, o): load(D / "offset16k" / f"{m}_s{s}_off{o}.json") for m in ("QWAB", "PaTH") for s in (42, 43, 44) for o in OFFS}
L += ["## Evidence-block offset sweep (1000 fixed samples per run; F1 and EM, mean ± std over seeds 42–44)", "",
      "| Evidence block starts at | QWAB F1 | PaTH F1 | QWAB − PaTH F1 (42 / 43 / 44) | mean ± std | QWAB EM | PaTH EM | n |",
      "|---|---|---|---|---|---|---|---|"]
for o in OFFS:
    if any(runs[(m, s, o)] is None for m in ("QWAB", "PaTH") for s in (42, 43, 44)):
        L.append(f"| {o} | incomplete | | | | | | |"); continue
    ids = sorted(set.intersection(*[set(runs[(m, s, o)]) for m in ("QWAB", "PaTH") for s in (42, 43, 44)]))
    f1 = {(m, s): 100 * np.mean([runs[(m, s, o)][i]["f1"] for i in ids]) for m in ("QWAB", "PaTH") for s in (42, 43, 44)}
    em = {(m, s): 100 * np.mean([runs[(m, s, o)][i]["em"] for i in ids]) for m in ("QWAB", "PaTH") for s in (42, 43, 44)}
    d = [f1[("QWAB", s)] - f1[("PaTH", s)] for s in (42, 43, 44)]
    st = np.median([runs[("QWAB", 42, o)][i]["ev_start"] for i in ids])
    L.append(f"| token ~{int(st)} (offset {o}) | {ms([f1[('QWAB', s)] for s in (42, 43, 44)])} | {ms([f1[('PaTH', s)] for s in (42, 43, 44)])} | "
             + " / ".join(f"{x:+.2f}" for x in d) + f" | {ms(d, True)} | {ms([em[('QWAB', s)] for s in (42, 43, 44)])} | "
             f"{ms([em[('PaTH', s)] for s in (42, 43, 44)])} | {len(ids)} |")
L.append("")

# ---------------- (3) grafting ----------------
GP = ["trans", "trans_L0-7", "trans_L8-15", "trans_L16-23", "qk", "vo", "mlp", "ln"]
GQ = ["trans", "qk", "vo", "mlp"]
NAME = {"trans": "PaTH transition (w, β), all layers", "trans_L0-7": "transition, layers 0–7", "trans_L8-15": "transition, layers 8–15",
        "trans_L16-23": "transition, layers 16–23", "qk": "query/key projections", "vo": "value/output projections",
        "mlp": "MLP", "ln": "LayerNorms"}
L += ["## Weight grafting at L16384 (offset 0; same pretrained init; 1000 fixed samples)", "",
      "| Model | s43 F1 | s44 F1 | gap recovered / retained (s43 / s44) |", "|---|---|---|---|"]
base = {}
for s in (43, 44):
    for m in ("QWAB", "PaTH"):
        r = runs.get((m, s, 0))
        base[(m, s)] = None if r is None else r
for m in ("PaTH", "QWAB"):
    v = [None if base[(m, s)] is None else 100 * np.mean([x["f1"] for x in base[(m, s)].values()]) for s in (43, 44)]
    L.append(f"| {m} (no graft) | " + " | ".join("—" if x is None else f"{x:.2f}" for x in v) + " | — |")


def graft_row(label, fname, mode):
    cells, frac = [], []
    for s in (43, 44):
        g = load(D / "graft16k" / fname.format(s=s))
        if g is None or base[("QWAB", s)] is None or base[("PaTH", s)] is None:
            cells.append("—"); frac.append(None); continue
        ids = sorted(set(g) & set(base[("QWAB", s)]) & set(base[("PaTH", s)]))
        fg = 100 * np.mean([g[i]["f1"] for i in ids])
        fq = 100 * np.mean([base[("QWAB", s)][i]["f1"] for i in ids]); fp = 100 * np.mean([base[("PaTH", s)][i]["f1"] for i in ids])
        cells.append(f"{fg:.2f}")
        frac.append((fg - fp) / (fq - fp) if abs(fq - fp) > 1e-9 else None)
    fr = " / ".join("—" if x is None else f"{100*x:.0f}%" for x in frac)
    L.append(f"| {label} | " + " | ".join(cells) + f" | {fr} |")


for g in GP:
    graft_row(f"PaTH + QWAB's {NAME[g]}", "PaTH_s{s}+QWAB_" + g + ".json", "rec")
for g in GQ:
    graft_row(f"QWAB + PaTH's {NAME[g]}", "QWAB_s{s}+PaTH_" + g + ".json", "ret")
L += ["", "Gap recovered (PaTH-based rows): share of the QWAB − PaTH F1 gap obtained by grafting only that group into PaTH. "
      "Gap retained (QWAB-based rows): share of the gap QWAB keeps after receiving PaTH's group (100% = nothing lost).", ""]
OUT.write_text("\n".join(L))
print("\n".join(L))
