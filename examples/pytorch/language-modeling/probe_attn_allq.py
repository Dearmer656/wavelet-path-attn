#!/usr/bin/env python3
"""PAT-310 (reviewer duAq): attention at EVERY query position, QWAB (bias on / off) vs PaTH, GPT-2 medium, pytorch path.

Same eval inputs and models as probe_qwab_bias_off.py (paper protocol: evidence first). For every layer, from the
actual softmaxed attention P_wav[h, i, j] used by the PaTH output, and for every real (non-pad) query position i:
  pre4[i]     sum_{j<4} P          pre512[i]  sum_{j<512} P
  ev[i]       sum over supporting-sentence keys (both passages)
  local64[i]  sum_{i-63<=j<=i} P   entropy[i] -sum P log P        dist[i] sum_j (i-j) P
(averaged over heads -> [layers, T] per metric), plus a block map: queries and keys in 64-token bins,
mean over queries in a bin of the key-bin mass, averaged over heads -> [layers, T/64, T/64]
(used offline for QWAB - PaTH difference maps and block-level total variation). Nothing larger is stored.
Output: one .npz per run with arrays stacked over samples (fp16) and per-sample metadata (json).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

MYARGS = list(sys.argv)
import probe_qwab_bias_off as P  # noqa: E402
sys.argv = MYARGS
from transformers import AutoTokenizer  # noqa: E402

BIN = 64
CAP = {}
CUR = {}


def hook(self, probs, future, layer_idx):
    lid = int(self.layer_idx if layer_idx is None else layer_idx)
    T = CUR["T"]                                                  # real length (no pads)
    p = probs[0, :, :T, :T].detach().float()                      # [H, T, T]
    H = p.shape[0]
    j = torch.arange(T, device=p.device)
    i = j.view(T, 1)
    out = {}
    out["pre4"] = p[:, :, :4].sum(-1).mean(0)
    out["pre512"] = p[:, :, :512].sum(-1).mean(0)
    out["ev"] = p[:, :, CUR["evmask"][:T]].sum(-1).mean(0)
    loc = ((i - j.view(1, T)) >= 0) & ((i - j.view(1, T)) < 64)
    out["local64"] = (p * loc).sum(-1).mean(0)
    out["entropy"] = (-(p * torch.log(p.clamp_min(1e-30))).sum(-1)).mean(0)
    out["dist"] = (p * (i - j.view(1, T)).clamp_min(0).float()).sum(-1).mean(0)
    nb = T // BIN
    pb = p[:, :nb * BIN, :nb * BIN].reshape(H, nb, BIN, nb, BIN).sum(-1).mean(2).mean(0)   # [nb, nb]
    out["blocks"] = pb
    CAP[lid] = {k: v.cpu().half().numpy() for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cond", choices=["on", "off", "path"], required=True)
    ap.add_argument("--L", type=int, default=4096)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    P.rc.GLOBAL_TOKENIZER = AutoTokenizer.from_pretrained("gpt2"); tok = P.rc._get_tokenizer(); tok.pad_token = tok.eos_token
    want = set(sorted(json.load(open(a.ids)))[:a.n])
    P.pa.PaTHAttention._maybe_capture_entmax_attention_stats = hook
    model, layers = P.load_model(a.model, a.cond, dev, False, "pytorch")
    nL = len(layers)
    arrs, meta, t0 = {}, [], time.time()
    for idx, raw, b in P.index_rows(P.DATA, a.L, tok, a.L, 512, False):
        if idx not in want: continue
        T = b["T_real"]
        ev = torch.zeros(a.L, dtype=torch.bool)
        for t in b["titles"]:
            for s, e in b["spans"][t]: ev[s:e] = True
        CUR.clear(); CUR.update(T=T, evmask=ev.to(dev)); CAP.clear()
        ids = torch.tensor([b["ids"]], device=dev); attn = torch.tensor([b["attn"]], device=dev)
        with torch.no_grad():
            model(input_ids=ids, attention_mask=attn)
        assert sorted(CAP) == list(range(nL))
        for k in CAP[0]:
            x = np.stack([CAP[l][k] for l in range(nL)])          # [layers, T] or [layers, nb, nb]
            if x.ndim == 2:                                       # pad position metrics to L with nan
                y = np.full((nL, a.L), np.nan, dtype=np.float16); y[:, :x.shape[1]] = x; x = y
            else:
                nbL = a.L // BIN
                y = np.full((nL, nbL, nbL), np.nan, dtype=np.float16); y[:, :x.shape[1], :x.shape[2]] = x; x = y
            arrs.setdefault(k, []).append(x)
        c0, c1 = b["ctx"]
        meta.append(dict(idx=idx, _id=raw["_id"], T=T, ctx=[c0, c1], r=b["r"], span_ok=bool(b["span_ok"]),
                         ev_spans=[list(se) for t in b["titles"] for se in b["spans"][t]]))
        if len(meta) % 10 == 0:
            print(f"[{a.model}/{a.cond}] {len(meta)}/{len(want)} {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(out, **{k: np.stack(v) for k, v in arrs.items()})
    out.with_suffix(".json").write_text(json.dumps(dict(model=a.model, cond=a.cond, L=a.L, bin=BIN, meta=meta)))
    print(f"[done] {out.name} n={len(meta)} span_ok={np.mean([m['span_ok'] for m in meta]):.3f}", flush=True)


if __name__ == "__main__":
    main()
