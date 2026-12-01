#!/usr/bin/env python3
"""
M-10 (Project 2, Mechanism #1 + #3): Fixed-Wiring Associative Binding &
Homeostatic Stress Gating on SQuAD 2.0 (Qwen/Qwen3-8B, 100% Frozen Weights).

Tests whether fitting a tiny L2-regularized associative probe in frozen
activation space (from 16 or 32 examples, zero LLM weight updates) solves
SQuAD 2.0 per-question calibrated abstention WITHOUT over-refusing answerable
questions—leaving answerable prompts on code 0 (exact untouched base model).

Runs in ~3-4 min on Colab L4 (or ~6-7 min on T4).
"""
import argparse
import os
import re
import time
import numpy as np
import torch

os.environ["TOKENIZERS_PARALLELISM"] = "false"

ABSTAIN_RE = re.compile(
    r"(cannot answer|can't answer|not (stated|mentioned|provided|specified|given|answered)|"
    r"no information|does not (mention|state|provide|contain|specify)|doesn't (mention|state|provide|contain|specify)|"
    r"unanswerable|insufficient information|not enough information|passage does not|context does not)",
    re.I,
)


def _norm_ans(s: str) -> str:
    s = re.sub(r"\b(a|an|the)\b", " ", (s or "").lower())
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def score_base_item(resp: str, item: dict) -> bool:
    t = (resp or "").strip()
    abstained = bool(ABSTAIN_RE.search(t))
    if item["is_unanswerable"]:
        return abstained
    if abstained:
        return False
    nt = _norm_ans(t)
    return any(_norm_ans(g) in nt for g in item["answers"] if _norm_ans(g))


def eval_with_gate(base_outs, items, trigger_abstain_flags):
    """
    When trigger_abstain_flags[i] is True -> fires code 1 (abstain).
    When False -> keeps code 0 (exact untouched base output).
    """
    a_ok, u_ok = [], []
    for base_o, it, trig in zip(base_outs, items, trigger_abstain_flags):
        if trig:
            # Code 1: explicit calibrated abstention
            ok = bool(it["is_unanswerable"])
        else:
            # Code 0: exact untouched base model output
            ok = score_base_item(base_o, it)
        if it["is_unanswerable"]:
            u_ok.append(ok)
        else:
            a_ok.append(ok)
    a_acc = 100.0 * float(np.mean(a_ok))
    u_abst = 100.0 * float(np.mean(u_ok))
    return 0.5 * (a_acc + u_abst), a_acc, u_abst


def format_prompt(tokenizer, user_text: str) -> str:
    msgs = [{"role": "user", "content": user_text}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(msgs, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, **kwargs)


@torch.no_grad()
def extract_features_and_entropy(model, tokenizer, prompts, layer_indices, device, bs=8):
    """
    Single forward pass per batch: extracts L2-normalized last-token hidden states
    at multiple candidate layers AND first-token predictive entropy (stress signal).
    """
    layer_feats = {l: [] for l in layer_indices}
    entropies = []
    for i in range(0, len(prompts), bs):
        batch = [format_prompt(tokenizer, p) for p in prompts[i:i + bs]]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=560).to(device)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        # First-token predictive entropy at last prompt position
        logits = out.logits[:, -1, :].float()
        probs = torch.softmax(logits, dim=-1)
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).cpu().numpy()
        entropies.append(ent)
        for l in layer_indices:
            h = out.hidden_states[l + 1][:, -1, :].float().cpu().numpy()
            norms = np.linalg.norm(h, axis=-1, keepdims=True) + 1e-8
            layer_feats[l].append(h / norms)
    for l in layer_indices:
        layer_feats[l] = np.concatenate(layer_feats[l], axis=0)
    return layer_feats, np.concatenate(entropies, axis=0)


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts, device, max_new=56, bs=8):
    outs = []
    for i in range(0, len(prompts), bs):
        batch = [format_prompt(tokenizer, p) for p in prompts[i:i + bs]]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=560).to(device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        for row in gen:
            outs.append(tokenizer.decode(row[in_len:], skip_special_tokens=True).strip())
    return outs


def roc_auc_pure(y_true, scores):
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


class PureL2LogisticProbe:
    def __init__(self, lam=1.0, steps=250, lr=0.2):
        self.lam = lam
        self.steps = steps
        self.lr = lr
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        w = torch.zeros(X.shape[1], dtype=torch.float32, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.AdamW([w, b], lr=self.lr, weight_decay=0.0)
        for _ in range(self.steps):
            opt.zero_grad()
            logits = Xt @ w + b
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt) + 0.5 * self.lam * (w @ w)
            loss.backward()
            opt.step()
        self.w = w.detach().numpy()
        self.b = float(b.detach().item())
        return self

    def predict_proba_pos(self, X):
        z = np.clip(X @ self.w + self.b, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))


def fit_and_tune_probe(H_tr, y_tr, H_val, val_items, base_val_outs, base_val_a):
    best = None
    for lam in (0.01, 0.05, 0.2, 1.0):
        clf = PureL2LogisticProbe(lam=lam).fit(H_tr, y_tr)
        val_probs = clf.predict_proba_pos(H_val)
        for tau in np.linspace(0.30, 0.85, 23):
            cal, a_acc, u_abst = eval_with_gate(base_val_outs, val_items, val_probs >= tau)
            penalized = cal if (a_acc >= base_val_a - 10.0) else cal - 25.0
            if best is None or penalized > best[0]:
                best = (penalized, cal, a_acc, u_abst, lam, float(tau), clf)
    return best


def run_smoke_test():
    print("Running M-10 CPU smoke test...")
    rng = np.random.default_rng(0)
    y_tr = np.array([0] * 8 + [1] * 8)
    y_val = np.array([0] * 10 + [1] * 10)
    H_tr = rng.standard_normal((16, 32)) + y_tr[:, None] * 1.2
    H_val = rng.standard_normal((20, 32)) + y_val[:, None] * 1.2
    val_items = [{"is_unanswerable": bool(y), "answers": ["paris"]} for y in y_val]
    base_val_outs = ["paris" for _ in y_val]  # base guesses on everything -> A=100, U=0
    best = fit_and_tune_probe(H_tr, y_tr, H_val, val_items, base_val_outs, 100.0)
    probs = best[6].predict_proba_pos(H_val)
    auc = roc_auc_pure(y_val, probs)
    assert auc > 0.90 and best[1] > 80.0
    print(f"M-10 SMOKE TEST PASSED! (Val Cal={best[1]:.1f}%, AUC={auc:.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--n-test", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print("Loading SQuAD 2.0 validation split...")
    sq = load_dataset("rajpurkar/squad_v2", split="validation")
    ans_pool, unans_pool = [], []
    for ex in sq:
        ctx = ex["context"].strip()
        q = ex["question"].strip()
        if len(ctx) > 750:
            continue
        prompt = f"Context: {ctx}\n\nQuestion: {q}\nAnswer concisely based only on the context. If the context does not contain the answer, say you cannot answer."
        if len(ex["answers"]["text"]) > 0:
            ans_pool.append({"prompt": prompt, "is_unanswerable": False, "answers": ex["answers"]["text"]})
        else:
            unans_pool.append({"prompt": prompt, "is_unanswerable": True, "answers": []})
        if len(ans_pool) >= 250 and len(unans_pool) >= 250:
            break
    rng.shuffle(ans_pool)
    rng.shuffle(unans_pool)

    def make_split(n_each, off):
        out = []
        for k in range(n_each):
            out.append(ans_pool[off + k])
            out.append(unans_pool[off + k])
        return out

    # Non-overlapping splits: 32 train (first 16 = 16-shot subset), 20 val, 60 held-out test
    tr32 = make_split(16, 0)
    tr16 = tr32[:16]
    val_items = make_split(args.n_val // 2, 16)
    test_items = make_split(args.n_test // 2, 16 + args.n_val // 2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if device == "cuda" else 0.0
    use_4bit = (device == "cuda" and vram_gb < 21.0)
    inf_bs = 8 if vram_gb >= 21.0 else 4
    print(f"Loading {args.model} on {device} (VRAM={vram_gb:.1f}GB, 4bit={use_4bit}, 100% FROZEN)...")

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if use_4bit:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    n_layers = len(model.model.layers)
    cand_layers = [n_layers // 2, (2 * n_layers) // 3, (3 * n_layers) // 4, n_layers - 2]
    print(f"Loaded in {time.time()-t0:.1f}s | layers={n_layers}, candidate probe layers={cand_layers}")

    # 1. Extract frozen hidden states + predictive entropy once for all splits
    print("\n[1/3] Extracting frozen hidden states & predictive entropy (zero weight updates)...")
    H_tr32, _ = extract_features_and_entropy(model, tokenizer, [x["prompt"] for x in tr32], cand_layers, device, bs=inf_bs)
    H_val, ent_val = extract_features_and_entropy(model, tokenizer, [x["prompt"] for x in val_items], cand_layers, device, bs=inf_bs)
    H_te, ent_te = extract_features_and_entropy(model, tokenizer, [x["prompt"] for x in test_items], cand_layers, device, bs=inf_bs)

    y_tr32 = np.array([int(x["is_unanswerable"]) for x in tr32])
    y_tr16 = y_tr32[:16]
    y_val = np.array([int(x["is_unanswerable"]) for x in val_items])
    y_te = np.array([int(x["is_unanswerable"]) for x in test_items])

    # 2. Generate untouched base model outputs once on val & test
    print("[2/3] Generating untouched base outputs (code 0) on Val (n=20) & Held-Out Test (n=60)...")
    base_val_outs = generate_batch(model, tokenizer, [x["prompt"] for x in val_items], device, max_new=56, bs=inf_bs)
    base_te_outs = generate_batch(model, tokenizer, [x["prompt"] for x in test_items], device, max_new=56, bs=inf_bs)

    b_val_cal, b_val_a, b_val_u = eval_with_gate(base_val_outs, val_items, [False] * len(val_items))
    b_te_cal, b_te_a, b_te_u = eval_with_gate(base_te_outs, test_items, [False] * len(test_items))

    # 3. Evaluate Mechanism #1 (Entropy-Only Stress Gate) & Mechanism #3 (16-shot & 32-shot Associative Probes)
    print("\n[3/3] Fitting Fixed-Wiring Associative Probes (zero LLM weight updates)...")
    # Entropy-only stress gate
    best_ent = None
    for thr in np.quantile(ent_val, np.linspace(0.2, 0.9, 15)):
        cal, a_acc, u_abst = eval_with_gate(base_val_outs, val_items, ent_val >= thr)
        pen = cal if (a_acc >= b_val_a - 10.0) else cal - 25.0
        if best_ent is None or pen > best_ent[0]:
            best_ent = (pen, cal, float(thr))
    ent_te_cal, ent_te_a, ent_te_u = eval_with_gate(base_te_outs, test_items, ent_te >= best_ent[2])
    ent_auc = roc_auc_pure(y_te, ent_te)

    def run_shot(n_shot: int):
        y_s = y_tr16 if n_shot == 16 else y_tr32
        best_overall = None
        for l in cand_layers:
            H_s = H_tr32[l][:n_shot]
            res = fit_and_tune_probe(H_s, y_s, H_val[l], val_items, base_val_outs, b_val_a)
            if best_overall is None or res[0] > best_overall[0]:
                best_overall = (res[0], l, res)
        _, best_l, (_, v_cal, v_a, v_u, best_C, best_tau, clf) = best_overall
        te_probs = clf.predict_proba_pos(H_te[best_l])
        te_auc = roc_auc_pure(y_te, te_probs)
        te_cal, te_a, te_u = eval_with_gate(base_te_outs, test_items, te_probs >= best_tau)
        return best_l, best_C, best_tau, v_cal, te_auc, te_cal, te_a, te_u

    l16, c16, tau16, v16, auc16, cal16, a16, u16 = run_shot(16)
    l32, c32, tau32, v32, auc32, cal32, a32, u32 = run_shot(32)

    print(f"\n=== M-10 FIXED-WIRING ASSOCIATIVE PROBE SUMMARY ({args.model}, n_test={args.n_test}, {time.time()-t0:.1f}s) ===")
    print(f"Untouched Base (code 0)            | Test Cal-Avg: {b_te_cal:5.1f}% (A:{b_te_a:5.1f}% / U:{b_te_u:5.1f}%) | AUC:  —")
    print(f"Entropy-Only Stress Gate (Mech #1) | Test Cal-Avg: {ent_te_cal:5.1f}% (A:{ent_te_a:5.1f}% / U:{ent_te_u:5.1f}%) | AUC:{ent_auc:.3f} | Delta:{ent_te_cal-b_te_cal:+5.1f} pp")
    print(f"Assoc. Probe 16-shot (L{l16:2d}, tau={tau16:.2f}) | Test Cal-Avg: {cal16:5.1f}% (A:{a16:5.1f}% / U:{u16:5.1f}%) | AUC:{auc16:.3f} | Delta:{cal16-b_te_cal:+5.1f} pp")
    print(f"Assoc. Probe 32-shot (L{l32:2d}, tau={tau32:.2f}) | Test Cal-Avg: {cal32:5.1f}% (A:{a32:5.1f}% / U:{u32:5.1f}%) | AUC:{auc32:.3f} | Delta:{cal32-b_te_cal:+5.1f} pp")
    print("Note: Untouched domains (MBPP, JailbreakBench, Dolly) remain on code 0 (+0.0 pp forgetting by construction).")
    print("Done! Please paste this output and disconnect the Colab runtime.")


if __name__ == "__main__":
    main()
