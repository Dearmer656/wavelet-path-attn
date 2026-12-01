#!/usr/bin/env python3
"""PAT-310 (reviewer duAq): aggregate probe_qwab_bias_off.py outputs (CPU only).

Conditions: A = QWAB on, B = QWAB off (inference-time bias zeroed), C = PaTH baseline (Table 7 seeds).
Placements: front500 (paper protocol, evidence first; single bucket) and doc500 (doc order, five evidence-start
percentile buckets over context tokens, 100 samples per placement quintile).
Per sample, attention metrics at the last prompt token are averaged over all layers and heads:
  pre4, pre512 (prefix mass), ev (both supporting passages), evA, evB,
  hit32_far (Hit@32 of the best supporting key among context keys at position >= 512, either passage),
  log10rank_far (log10 rank of that key); far-key metrics only for samples whose evidence starts at >= 512.
Gate: mean over layers of the QWAB gate at the last prompt token (A and B; B runs the router but adds no bias).
Std is over the three seeds with divisor = number of seeds.
"""
import json, sys
from pathlib import Path
import numpy as np

D = Path(sys.argv[1] if len(sys.argv) > 1 else "/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/main")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/summary.md")
SEEDS = (42, 43, 44)
COND = {"A": "QWAB_s{s}_on", "B": "QWAB_s{s}_off", "C": "PaTH_s{s}_path"}
BUCKETS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]


def load(name, pl):
    f = D / f"{name}_{pl}500.json"
    if not f.exists():
        return None
    return {r["idx"]: r for r in json.loads(f.read_text())["recs"]}


def per_sample(r):
    Lr = r["layers"]
    o = dict(f1=100 * r["f1"], em=100 * r["em"], span_ok=r["span_ok"],
             pre4=np.mean(Lr["pre4"]), pre512=np.mean(Lr["pre512"]),
             ev=np.mean(Lr["ev_all"]), evA=np.mean(Lr["ev_A"]), evB=np.mean(Lr["ev_B"]))
    if r["ev_start"] >= 512 and "hit32_far_all" in Lr:
        o["hit32_far"] = np.mean(Lr["hit32_far_all"])
        o["log10rank_far"] = np.mean(np.log10(np.array(Lr["rank_far_all"])))
        if "hit32_far_A" in Lr: o["hit32_far_A"] = np.mean(Lr["hit32_far_A"])
        if "hit32_far_B" in Lr: o["hit32_far_B"] = np.mean(Lr["hit32_far_B"])
    if r.get("gate") is not None:
        o["gate"] = float(np.mean(r["gate"]))
    return o


def bucket_of(r, pl):
    if pl == "front":
        return None
    p = r["ev_start_pct"]
    for i, (lo, hi) in enumerate(BUCKETS):
        if lo <= p < hi:
            return i
    return len(BUCKETS) - 1


METRICS = ["f1", "em", "pre4", "pre512", "ev", "evA", "evB", "hit32_far", "hit32_far_A", "hit32_far_B", "log10rank_far", "gate"]
SCALE = {"pre4": 100, "pre512": 100, "ev": 100, "evA": 100, "evB": 100, "hit32_far": 100, "hit32_far_A": 100, "hit32_far_B": 100}


def fmt(vals, k):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], dtype=float) * SCALE.get(k, 1)
    if len(v) == 0:
        return "—"
    return f"{v.mean():.2f} ± {v.std():.2f}" if len(v) > 1 else f"{v[0]:.2f}"


lines = ["# QWAB inference-time bias on/off (GPT-2 medium, HotpotQA-Long L4096)", "",
         "A = QWAB on, B = QWAB off (bias zeroed at inference), C = PaTH. Mass/Hit in %, averaged over 24 layers x 16 heads "
         "at the last prompt token; mean ± std over seeds 42-44 (divisor 3). Far-key metrics: context keys at position >= 512, "
         "samples whose evidence starts at >= 512 only.", ""]
allres = {}
for pl in ("front", "doc"):
    data = {}
    for c, pat in COND.items():
        for s in SEEDS:
            data[(c, s)] = load(pat.format(s=s), pl)
    if any(v is None for v in data.values()):
        lines.append(f"## {pl}: incomplete ({[k for k, v in data.items() if v is None]})"); continue
    common = sorted(set.intersection(*[set(v) for v in data.values()]))
    ref = data[("A", 42)]
    groups = [("All", common)]
    if pl == "doc":
        for i, (lo, hi) in enumerate(BUCKETS):
            groups.append((f"evidence start {int(lo*100)}–{min(100,int(hi*100))}%", [x for x in common if bucket_of(ref[x], pl) == i]))
    lines += [f"## {'Paper protocol (evidence first)' if pl == 'front' else 'Doc order'} — n = {len(common)} samples per seed/condition", ""]
    span_ok = np.mean([data[k][x]["span_ok"] for k in data for x in common])
    lines.append(f"Evidence-span alignment: {100*span_ok:.1f}% of (sample, run) pairs decode exactly to the supporting sentences.")
    chg = [np.mean([data[("A", s)][x]["pred_ids"] != data[("B", s)][x]["pred_ids"] for x in common]) for s in SEEDS]
    lines.append(f"Fraction of samples whose predicted answer tokens change A→B: " + ", ".join(f"s{s} {100*c:.1f}%" for s, c in zip(SEEDS, chg)))
    lines.append("")
    for gname, ids in groups:
        if not ids: continue
        lines += [f"### {gname} (n = {len(ids)})", "", "| Metric | A: QWAB on | B: QWAB off | C: PaTH | A−B per seed (42/43/44) | A−B mean ± std |", "|---|---|---|---|---|---|"]
        for k in METRICS:
            per = {}
            for c in COND:
                per[c] = []
                for s in SEEDS:
                    vals = [per_sample(data[(c, s)][x]).get(k) for x in ids]
                    vals = [v for v in vals if v is not None]
                    per[c].append(np.mean(vals) if vals else None)
            if all(v is None for c in per for v in per[c]):
                continue
            d = [(a - b) if (a is not None and b is not None) else None for a, b in zip(per["A"], per["B"])]
            sc = SCALE.get(k, 1)
            dd = " / ".join("—" if x is None else f"{x*sc:+.2f}" for x in d)
            lines.append(f"| {k} | {fmt(per['A'], k)} | {fmt(per['B'], k)} | {fmt(per['C'], k)} | {dd} | {fmt(d, k)} |")
            allres[(pl, gname, k)] = per
        lines.append("")
OUT.write_text("\n".join(lines))
print("\n".join(lines))
