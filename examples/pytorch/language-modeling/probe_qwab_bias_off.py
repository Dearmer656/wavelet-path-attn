#!/usr/bin/env python3
"""PAT-310 (reviewer duAq): inference-only QWAB bias on/off probe, GPT-2 medium, HotpotQA-Long, pytorch PaTH path.

Conditions
  on   : QWAB checkpoint, normal inference (wavelet logit bias applied).
  off  : same checkpoint, wavelet_logit_bias_eval_mult=0 -> the additive QWAB logit bias is multiplied by 0 in every
         layer just before it is added to the raw PaTH logits (path_attn.py, eff_to_add_final). Router, gate and all
         PaTH operations still run unchanged.
  path : PaTH baseline checkpoint (paper Table 7 seeds), normal inference.

Inputs are built exactly as run_clm.py build_hotpot_qa does for eval (hotpot_question_position != "before"):
  "Context:\n" + build_context_budgeted(...) + "\nQuestion: q\n" + "Answer:" + " gold" + eos, padded to block_size,
  with the bucket length filter (xsum_bucket_size, default 512). The eval record index (sample_index) is the running
  index over non-discarded rows of the jsonl with meta.target_total_tokens == L, in file order.

Per example we read, at the last prompt token r (the position that predicts the first answer token):
  * the post-softmax attention row P_wav[h, r, :] actually used by the PaTH attention output (hook
    _maybe_capture_entmax_attention_stats), per layer and head, and aggregate it online (no full matrix saved):
      prefix4 / prefix512 mass, evidence mass of supporting passage A / B / both (supporting sentences of each
      supporting title, token spans from build_context_budgeted(return_layout=True)),
      rank of the best supporting key among context keys at position >= 512 (and >= 4), Hit@32 per passage there.
  * the per-layer QWAB gate g0 at r (on/off; head-shared).
  * teacher-forced argmax prediction of the answer span -> F1 / EM with the evaluator's normalisation.
With --verify (short smoke test): also keeps the raw PaTH logits and checks that P_wav row == softmax(d^-0.5 * raw) for
"off" (bias exactly zero) and reports the effective bias range for "on"; checks row sums.
"""
import argparse, json, re, string, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch

MYARGS = list(sys.argv)
sys.argv = ["x"]
sys.path.insert(0, "/project/nlp-work5/hongyu-s/transformers/examples/pytorch/language-modeling")
sys.path.insert(0, "/project/nlp-work5/hongyu-s/transformers/src")
sys.path.insert(0, "/project/nlp-work5/hongyu-s/flash-linear-attention")
import run_clm as rc
import fla.layers.path_attn as pa
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from probe_path_transport_far_near import apply_supply_cfg
sys.argv = MYARGS

R = Path("/cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/runs")
MODELS = {
    "QWAB_s42": R / "mix_medium_K1_rho256_ricker_s42", "QWAB_s43": R / "mix_medium_K1_rho256_ricker_s43",
    "QWAB_s44": R / "mix_medium_K1_rho256_ricker_s44",
    # paper Table 7 PaTH seeds
    "PaTH_s42": R / "mix_medium_owt_PA_10ep", "PaTH_s43": R / "mix_medium_PA_only_s43", "PaTH_s44": R / "mix_medium_PA_only_s44",
}
DATA = "/cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform.jsonl"
PREFIX_FAR = 512
HIT_K = 32


def normalize(s):
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())


def f1_score(pred, ref):
    p, r = normalize(pred).split(), normalize(ref).split()
    if len(p) == 0 and len(r) == 0: return 1.0
    if len(p) == 0 or len(r) == 0: return 0.0
    c = sum((Counter(p) & Counter(r)).values())
    if c == 0: return 0.0
    pr, rr = c / len(p), c / len(r)
    return 2 * pr * rr / (pr + rr)


def to_hf_record(rec):
    """Same field mapping run_clm.py applies when loading --hotpot_long_jsonl."""
    return {"_id": rec["_id"], "question": rec["question"], "answer": rec["answer"],
            "supporting_facts": {"title": [sf[0] for sf in rec["supporting_facts"]],
                                 "sent_id": [sf[1] for sf in rec["supporting_facts"]]},
            "context": {"title": [c[0] for c in rec["context"]], "sentences": [c[1] for c in rec["context"]]},
            "placement_pct": float(rec["meta"].get("placement_actual_pct", -1.0))}


def build_eval_input(ex, tok, block_size, bucket_size, respect_doc_order, offset=0):
    q, gold = ex.get("question", ""), ex.get("answer", "")
    if not isinstance(q, str) or not isinstance(gold, str) or len(gold.strip()) == 0:
        return None
    prefix_ids = tok("Context:\n", add_special_tokens=True, truncation=False)["input_ids"]
    q_ids = tok(f"\nQuestion: {q}\n", add_special_tokens=False, truncation=False)["input_ids"]
    ans_prompt_ids = tok("Answer:", add_special_tokens=False, truncation=False)["input_ids"]
    suffix_ids = q_ids + ans_prompt_ids
    ans_ids = tok(" " + gold.strip(), add_special_tokens=False)["input_ids"]
    budget_context = block_size - len(prefix_ids) - len(suffix_ids) - len(ans_ids) - 1
    lower = max(0, block_size - bucket_size) if bucket_size > 0 else 0
    min_ctx = max(0, (lower + 1) - (len(prefix_ids) + len(suffix_ids) + len(ans_ids) + 1))
    out = rc.build_context_budgeted(ex, budget_context, prefer_same_title=True, min_tokens=min_ctx,
                                    respect_doc_order=respect_doc_order, support_offset_range=(offset, offset), return_layout=True)
    if out[0] is None:
        return None
    _, ctx_ids, _, layout = out
    prompt = prefix_ids + list(ctx_ids) + suffix_ids
    ids = prompt + ans_ids + [tok.eos_token_id]
    L = len(ids)
    if L > block_size or (bucket_size > 0 and L <= lower):
        return None
    pad = block_size - L
    c0 = len(prefix_ids)
    sf = rc._get_supporting_pairs(ex)
    titles = []
    for t, _ in sf:
        if t not in titles: titles.append(t)
    spans = {t: [] for t in titles}
    t2s = rc._build_title2sents(ex)
    span_ok = True
    for (t, sid, is_sup, s, e) in layout:
        if is_sup:
            spans[t].append((c0 + s, c0 + e))
            # alignment check: the span's tokens in the final prompt decode to exactly "title: sentence"
            span_ok &= tok.decode(ids[c0 + s:c0 + e]) == f"{t}: {t2s[t][sid]}"
    return dict(ids=ids + [tok.pad_token_id] * pad, attn=[1] * L + [0] * pad, r=len(prompt) - 1,
                ans_ids=ans_ids, ctx=(c0, c0 + len(ctx_ids)), titles=titles, spans=spans, T_real=L, span_ok=span_ok)


def index_rows(path, L, tok, block_size, bucket_size, respect_doc_order, offset=0):
    """Yields (eval_index, raw_record, built) in eval order (non-discarded rows only)."""
    idx = 0
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            if rec["meta"]["target_total_tokens"] != L: continue
            b = build_eval_input(to_hf_record(rec), tok, block_size, bucket_size, respect_doc_order, offset)
            if b is None: continue
            yield idx, rec, b
            idx += 1


CAP = {}
CUR = {}


def hook(self, probs, future, layer_idx):
    lid = int(self.layer_idx if layer_idx is None else layer_idx)
    r = CUR["r"]
    p = probs[0, :, r, :r + 1].detach().double()                        # [H, r+1]
    H = p.shape[0]
    d = {}
    d["rowsum"] = p.sum(-1).float().cpu().numpy()
    d["pre4"] = p[:, :4].sum(-1).float().cpu().numpy()
    d["pre512"] = p[:, :PREFIX_FAR].sum(-1).float().cpu().numpy()
    # PAT-310 exp1 (attention vs length): distance-binned mass and entropy of the row
    d["last512"] = p[:, max(0, r + 1 - PREFIX_FAR):].sum(-1).float().cpu().numpy()
    d["entropy"] = (-(p * torch.log(p.clamp_min(1e-300))).sum(-1)).float().cpu().numpy()
    c0, c1 = CUR["ctx"]
    masks = CUR["masks"]                                                # dict name -> bool tensor [r+1]
    for nm, m in masks.items():
        d["ev_" + nm] = p[:, m].sum(-1).float().cpu().numpy()
    for tag, lo in (("far", max(PREFIX_FAR, c0)), ("np4", max(4, c0))):
        if lo >= c1:
            continue
        cand = p[:, lo:c1]                                              # [H, n]
        order = torch.argsort(cand, dim=-1, descending=True)
        rank_of = torch.empty_like(order); rank_of.scatter_(1, order, torch.arange(cand.shape[1], device=order.device).expand_as(order))
        for nm in ("A", "B", "all"):
            m = masks[nm][lo:c1]
            if not bool(m.any()):
                continue
            rk = rank_of[:, m]                                          # [H, k] 0-based ranks of evidence keys
            best = rk.min(-1).values
            d[f"rank_{tag}_{nm}"] = (best + 1).float().cpu().numpy()
            d[f"hit{HIT_K}_{tag}_{nm}"] = (best < HIT_K).float().cpu().numpy()
    if CUR.get("verify"):
        raw = getattr(self, "_last_pa_raw_logits_unconditional", None)
        if raw is not None:
            hd = self.head_dim if hasattr(self, "head_dim") else None
            scale = float(hd) ** -0.5
            ref = torch.softmax(raw[0, :, r, :r + 1].double() * scale, dim=-1)
            d["maxdiff_vs_nobias"] = (p - ref).abs().max(-1).values.float().cpu().numpy()
            eff = (torch.log(p.clamp_min(1e-300)) - torch.log(ref.clamp_min(1e-300))) / scale   # = bias_j - const
            eff = eff - eff[:, -1:]
            d["effbias_range"] = (eff.max(-1).values - eff.min(-1).values).float().cpu().numpy()
        # free the per-layer debug copies right away (they are [B,H,T,T] fp32 per layer)
        self._last_pa_raw_logits_unconditional = None
        if hasattr(self, "_last_logits_full"):
            self._last_logits_full = None
    CAP[lid] = d


GRAFT_GROUPS = {  # parameter-name patterns for weight grafting (same architecture, same pretrained init)
    "trans": r"\.attn\.core\.(w_proj|bt_proj)\.",   # PaTH transition: Householder directions w and beta
    "qk": r"\.attn\.core\.(q_proj|k_proj)\.",
    "vo": r"\.attn\.core\.(v_proj|o_proj)\.",
    "mlp": r"\.mlp\.",
    "ln": r"(\.ln_1\.|\.ln_2\.|^transformer\.ln_f\.)",
    "emb": r"^transformer\.wte\.",
}


def graft(model, donor_name, spec):
    """Copy donor parameters into model for groups in spec, e.g. 'trans' or 'trans@0-7,mlp'. Returns #tensors copied."""
    from safetensors.torch import load_file
    donor = load_file(str(MODELS[donor_name] / "checkpoint-15000" / "model.safetensors"))
    sd = model.state_dict()
    n = 0
    for g in spec.split(","):
        name, _, lr = g.partition("@")
        lo, hi = (int(x) for x in lr.split("-")) if lr else (0, 10 ** 9)
        rx = re.compile(GRAFT_GROUPS[name])
        for k, v in donor.items():
            if not rx.search(k): continue
            mm = re.search(r"\.h\.(\d+)\.", k)
            if mm and not (lo <= int(mm.group(1)) <= hi): continue
            if name == "ln" and not mm and lr: continue
            assert k in sd and sd[k].shape == v.shape, k
            sd[k].copy_(v.to(sd[k].device, sd[k].dtype)); n += 1
    return n


def load_model(name, cond, dev, verify, impl="pytorch"):
    ck = MODELS[name] / "checkpoint-15000"
    cfg = AutoConfig.from_pretrained(ck); apply_supply_cfg(cfg, ck.parent)
    if not hasattr(cfg, "wavelet_ctxscale_k"):  # PaTH baseline: ckpt carries unused K=8 ctxscale params
        cfg.wavelet_ctxscale_k = 8
        mx = getattr(cfg, "wavelet_ctxscale_scale_max_exp", 14.0)
        if not isinstance(mx, (list, tuple)): cfg.wavelet_ctxscale_scale_max_exp = [float(mx)] * 8
    # impl="triton": parallel_path_attn, which never applies the QWAB bias (= bias off); attention rows not captured
    cfg.attn_implementation = "path_attn"; cfg.path_attn_impl = impl
    cfg.wavelet_logit_bias_log_every = 10 ** 9; cfg.wavelet_ctxscale_eval_log_once = False
    if cond == "off":
        cfg.wavelet_logit_bias_eval_mult = 0.0
    model = AutoModelForCausalLM.from_pretrained(ck, config=cfg, torch_dtype=torch.float32).to(dev).eval()
    layers = [m for m in model.modules() if isinstance(m, pa.PaTHAttention)]
    for m in layers:
        m._capture_debug_tensors = bool(verify)
        if cond == "off": m.wavelet_logit_bias_eval_mult = 0.0
    return model, layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cond", choices=["on", "off", "path"], required=True)
    ap.add_argument("--L", type=int, default=4096)
    ap.add_argument("--bucket", type=int, default=512)
    ap.add_argument("--placement", choices=["front", "doc"], default="front")
    ap.add_argument("--ids", required=True, help="json file: list of eval indices to run")
    ap.add_argument("--records", default="", help="stored eval records jsonl to compare predictions against")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--impl", choices=["pytorch", "triton"], default="pytorch")
    ap.add_argument("--data", default=DATA, help="hotpot_long jsonl (e.g. the L16384 large_pool file)")
    ap.add_argument("--offset", type=int, default=0, help="move the supporting block to start this many context tokens in")
    ap.add_argument("--graft_from", default="", help="donor model name for weight grafting")
    ap.add_argument("--graft", default="", help="groups to graft from donor, e.g. trans or trans@0-7,mlp")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    rc.GLOBAL_TOKENIZER = AutoTokenizer.from_pretrained("gpt2"); tok = rc._get_tokenizer()
    tok.pad_token = tok.eos_token  # as run_clm.py does before building hotpot eval inputs
    want = set(json.load(open(a.ids)))
    stored = {}
    if a.records:
        for line in open(a.records):
            x = json.loads(line); stored[int(x["sample_index"])] = x
    pa.PaTHAttention._maybe_capture_entmax_attention_stats = hook
    model, layers = load_model(a.model, a.cond, dev, a.verify, a.impl)
    if a.graft:
        n = graft(model, a.graft_from, a.graft)
        print(f"[graft] copied {n} tensors from {a.graft_from} groups={a.graft} into {a.model}", flush=True)
    capture = a.impl == "pytorch"
    nL = len(layers)
    recs, t0 = [], time.time()
    for idx, raw, b in index_rows(a.data, a.L, tok, a.L, a.bucket, a.placement == "doc", a.offset):
        if idx not in want: continue
        r = b["r"]
        masks = {}
        for k, t in zip(("A", "B"), b["titles"][:2]):
            m = torch.zeros(r + 1, dtype=torch.bool)
            for s, e in b["spans"][t]: m[s:e] = True
            masks[k] = m
        masks.setdefault("B", torch.zeros(r + 1, dtype=torch.bool))
        masks["all"] = masks["A"] | masks["B"]
        CUR.clear(); CUR.update(r=r, ctx=b["ctx"], masks={k: v.to(dev) for k, v in masks.items()}, verify=a.verify)
        CAP.clear()
        for m in layers: m._pat_g0_cap = {} if (capture and a.cond in ("on", "off")) else None
        ids = torch.tensor([b["ids"]], device=dev); attn = torch.tensor([b["attn"]], device=dev)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=attn).logits[0]
        if capture:
            assert sorted(CAP) == list(range(nL)), sorted(CAP)
        gate = None
        if capture and a.cond in ("on", "off"):
            gate = [float(m._pat_g0_cap["g0_gate"][-1][1][0, r, 0]) for m in layers]
            for m in layers: m._pat_g0_cap = None
        na = len(b["ans_ids"])
        pred_ids = logits[r:r + na].argmax(-1).tolist()
        pred_text = tok.decode(pred_ids, skip_special_tokens=True); ref_text = tok.decode(b["ans_ids"], skip_special_tokens=True)
        f1 = f1_score(pred_text, ref_text); em = float(normalize(pred_text) == normalize(ref_text))
        ev_starts = [min(s for s, _ in b["spans"][t]) for t in b["titles"] if b["spans"][t]]
        ev_ends = [max(e for _, e in b["spans"][t]) for t in b["titles"] if b["spans"][t]]
        c0, c1 = b["ctx"]
        rec = dict(idx=idx, _id=raw["_id"], r=r, T_real=b["T_real"], ctx=[c0, c1], span_ok=bool(b["span_ok"]),
                   ev_start=min(ev_starts), ev_end=max(ev_ends),
                   ev_start_pct=(min(ev_starts) - c0) / max(1, c1 - c0),
                   placement_meta=float(raw["meta"].get("placement_actual_pct", -1.0)),
                   n_ev_tok={k: int(v.sum()) for k, v in masks.items()},
                   pred_ids=pred_ids, label_ids=b["ans_ids"], f1=f1, em=em, gate=gate,
                   layers={k: np.stack([CAP[l][k] for l in range(nL)]).round(6).tolist()
                           for k in (CAP[0] if CAP else {}) if all(k in CAP[l] for l in range(nL))},
                   offset=a.offset, impl=a.impl, graft=(a.graft_from + ":" + a.graft) if a.graft else "")
        if idx in stored:
            s = stored[idx]
            rec["stored_match_label"] = s["label_ids"] == b["ans_ids"]
            rec["stored_match_pred"] = s["pred_ids"] == pred_ids
            rec["stored_f1"] = s["f1"]
        recs.append(rec)
        if len(recs) % 10 == 0:
            print(f"[{a.model}/{a.cond}/{a.placement}] {len(recs)}/{len(want)} {time.time()-t0:.0f}s", flush=True)
    out.write_text(json.dumps(dict(model=a.model, cond=a.cond, L=a.L, placement=a.placement, recs=recs)))
    f1m = np.mean([x["f1"] for x in recs]) if recs else float("nan")
    msg = f"[done] {out.name} n={len(recs)} F1={100*f1m:.2f} span_ok={np.mean([x['span_ok'] for x in recs]) if recs else 0:.3f}"
    cmp = [x for x in recs if "stored_match_pred" in x]
    if cmp:
        msg += (f" stored: label_match={np.mean([x['stored_match_label'] for x in cmp]):.3f}"
                f" pred_match={np.mean([x['stored_match_pred'] for x in cmp]):.3f} n={len(cmp)}")
    if a.verify and recs:
        md = np.max([np.max(x["layers"]["maxdiff_vs_nobias"]) for x in recs if "maxdiff_vs_nobias" in x["layers"]])
        rs = np.max([np.abs(np.array(x["layers"]["rowsum"]) - 1).max() for x in recs])
        er = np.max([np.max(x["layers"]["effbias_range"]) for x in recs if "effbias_range" in x["layers"]])
        msg += f" verify: max|P-softmax(raw)|={md:.2e} max|rowsum-1|={rs:.2e} max effbias range={er:.3f}"
    print(msg, flush=True)


if __name__ == "__main__":
    main()
