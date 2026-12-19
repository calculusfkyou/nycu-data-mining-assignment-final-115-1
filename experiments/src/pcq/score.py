"""LLM concept-questionnaire scoring: one shared-prefix forward per row, then all concept suffixes in one batch.

Feature for a yes/no concept = logsumexp(logits of Yes variants) - logsumexp(logits of No variants) at the first answer token.
"""
import glob
import os

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(path):
    # read-only use of a shared snapshot: never download, never write into it
    os.environ["HF_HUB_OFFLINE"] = "1"
    assert glob.glob(os.path.join(path, "*.safetensors")), f"no weights in {path}"
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True, device_map="cuda").eval()
    return tok, model


def variant_ids(tok, words):
    """Single-token ids for the given surface forms (with / without leading space)."""
    ids = set()
    for w in words:
        for s in (w, " " + w):
            t = tok.encode(s, add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
    return sorted(ids)


def load_concepts(path):
    cfg = yaml.safe_load(open(path))
    items = []  # (name, group, question_text, kind)
    for g, qs in cfg["groups"].items():
        for name, d in qs.items():
            items.append((name, g, d["q"], "yn"))
    items.append(("direct3", "D", cfg["direct3"]["q"], "letters3"))
    items.append(("direct9", "D", cfg["direct9"]["q"], "letters9"))
    return cfg, items


def truncate(tok, text, n):
    ids = tok.encode(text, add_special_tokens=False)
    return (tok.decode(ids[:n]), len(ids) > n, len(ids))


def context(iq, q, a):
    return (f"Reporter's full turn:\n{iq}\n\nThe specific question being evaluated:\n{q}\n\n"
            f"Politician's answer:\n{a}\n\n")


def full_ids(tok, system, ctx, question):
    suffix = "Question: " + question + ("" if "letter" in question else " Answer Yes or No.")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": ctx + suffix}]
    out = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
    if isinstance(out, dict) or hasattr(out, "input_ids"):  # transformers may return a BatchEncoding
        out = out["input_ids"]
    return list(out)


class Scorer:
    def __init__(self, tok, model, cfg, items):
        self.tok, self.model, self.cfg, self.items = tok, model, cfg, items
        self.yes = variant_ids(tok, ["Yes", "yes", "YES"])
        self.no = variant_ids(tok, ["No", "no", "NO"])
        self.letters = [variant_ids(tok, [L]) for L in "ABCDEFGHI"]
        assert self.yes and self.no and all(self.letters), "answer tokens must be single tokens"
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    @torch.no_grad()
    def score(self, iq, q, a):
        ctx = context(iq, q, a)
        seqs = [full_ids(self.tok, self.cfg["system"], ctx, it[2]) for it in self.items]
        # longest common prefix across all concept prompts = shared context
        L = min(len(s) for s in seqs)
        p = next((i for i in range(L) if len({s[i] for s in seqs}) > 1), L)
        p = min(p, L - 1)  # keep at least one suffix token per prompt
        dev = self.model.device
        pre = torch.tensor([seqs[0][:p]], device=dev)
        out = self.model(pre, use_cache=True, output_hidden_states=True)
        hidden = out.hidden_states[-1][0].float().mean(0).cpu().numpy()
        cache = out.past_key_values
        suf = [s[p:] for s in seqs]
        n, m = len(suf), max(len(s) for s in suf)
        ids = torch.full((n, m), self.pad, device=dev)
        mask = torch.zeros((n, p + m), dtype=torch.long, device=dev)
        mask[:, :p] = 1
        for i, s in enumerate(suf):  # right padding: last real token is read, pads after it are never attended to
            ids[i, :len(s)] = torch.tensor(s, device=dev)
            mask[i, p:p + len(s)] = 1
        cache.batch_repeat_interleave(n)
        logits = self.model(ids, attention_mask=mask, past_key_values=cache, use_cache=True).logits
        last = torch.tensor([len(s) - 1 for s in suf], device=dev)
        lp = torch.log_softmax(logits[torch.arange(n, device=dev), last].float(), -1)
        feats = {}
        for i, (name, g, _, kind) in enumerate(self.items):
            if kind == "yn":
                feats[name] = (torch.logsumexp(lp[i, self.yes], 0) - torch.logsumexp(lp[i, self.no], 0)).item()
            else:
                k = 3 if kind == "letters3" else 9
                for j in range(k):
                    feats[f"{name}_{'ABCDEFGHI'[j]}"] = torch.logsumexp(lp[i, self.letters[j]], 0).item()
        return feats, hidden, p

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=40):
        msgs = [{"role": "user", "content": prompt}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = {k: v.to(self.model.device) for k, v in ids.items()}
        out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.pad)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
