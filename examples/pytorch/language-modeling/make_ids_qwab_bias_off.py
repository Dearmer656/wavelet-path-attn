#!/usr/bin/env python3
"""PAT-310 (reviewer duAq): fixed sample-ID sets for probe_qwab_bias_off.py (CPU only, tokenisation).

front placement (paper protocol, evidence first): eval indices 0..N-1 in run_clm order;
  front500 = 500 indices drawn with RandomState(0), front50 = every 10th of them (smoke test).
doc placement (hotpot_respect_doc_order=True): eval indices in the same order; bucketed by the meta
  placement_actual_pct quintile of the jsonl row; doc500 = 100 per quintile (RandomState(1)), doc50 = 10 per quintile.
Also writes the evidence-start percentile (within context tokens) of every row for both placements.
"""
import json, sys
from pathlib import Path
import numpy as np

MYARGS = list(sys.argv)
import probe_qwab_bias_off as P  # noqa: E402  (sets sys.path / imports run_clm)
sys.argv = MYARGS
from transformers import AutoTokenizer  # noqa: E402

L = int(MYARGS[1]) if len(MYARGS) > 1 else 4096
out = Path(MYARGS[2] if len(MYARGS) > 2 else "/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids")
DATA = MYARGS[3] if len(MYARGS) > 3 else P.DATA
PLACEMENTS = MYARGS[4].split(",") if len(MYARGS) > 4 else ["front", "doc"]
out.mkdir(parents=True, exist_ok=True)
P.rc.GLOBAL_TOKENIZER = AutoTokenizer.from_pretrained("gpt2"); tok = P.rc._get_tokenizer(); tok.pad_token = tok.eos_token
for placement in PLACEMENTS:
    rows = []
    for idx, raw, b in P.index_rows(DATA, L, tok, L, 512, placement == "doc"):
        c0, c1 = b["ctx"]
        st = min(min(s for s, _ in b["spans"][t]) for t in b["titles"] if b["spans"][t])
        rows.append(dict(idx=idx, _id=raw["_id"], pmeta=float(raw["meta"].get("placement_actual_pct", -1.0)),
                         ev_start=st, ev_start_pct=(st - c0) / max(1, c1 - c0), T_real=b["T_real"]))
    (out / f"rows_{placement}_L{L}.json").write_text(json.dumps(rows))
    N = len(rows)
    if placement == "front":
        sel = sorted(np.random.RandomState(0).choice(N, 500, replace=False).tolist())
        sel1000 = sorted(np.random.RandomState(0).choice(N, 1000, replace=False).tolist())
        (out / f"front1000_L{L}.json").write_text(json.dumps(sel1000))
        (out / f"front500_L{L}.json").write_text(json.dumps(sel))
        (out / f"front50_L{L}.json").write_text(json.dumps(sel[::10]))
        st = np.array([r["ev_start"] for r in rows])
        print(f"front L{L}: N={N} evidence start token: min={st.min()} median={np.median(st):.0f} max={st.max()}; "
              f"frac start>=512: {(st >= 512).mean():.4f}")
    else:
        pm = np.array([r["pmeta"] for r in rows])
        q = np.digitize(pm, [0.2, 0.4, 0.6, 0.8])
        rs = np.random.RandomState(1)
        sel500, sel50 = [], []
        for b in range(5):
            pool = np.where(q == b)[0]
            pick = rs.choice(pool, 100, replace=False).tolist()
            sel500 += pick; sel50 += pick[:10]
        (out / f"doc500_L{L}.json").write_text(json.dumps(sorted(sel500)))
        (out / f"doc50_L{L}.json").write_text(json.dumps(sorted(sel50)))
        sp = np.array([r["ev_start_pct"] for r in rows]); st = np.array([r["ev_start"] for r in rows])
        print(f"doc L{L}: N={N} quintile counts={np.bincount(q, minlength=5).tolist()} "
              f"corr(meta pct, actual start pct)={np.corrcoef(pm, sp)[0, 1]:.3f} frac start>=512: {(st >= 512).mean():.4f}")
