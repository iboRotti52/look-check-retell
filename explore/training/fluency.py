"""Is the sentence broken? Judged by models that had no part in writing or choosing it (PLAN.md, criterion 2).

    python explore/training/fluency.py            # GPU, a few minutes -> out/fluency.json, out/fluency_check.json

cola: P(acceptable) from RoBERTa fine-tuned on CoLA. gpt2: negative log-likelihood per token. lint: word patterns that
no finished sentence has. Each measure is first tested on B_fit references, intact against the head noun of an object phrase cut.
"""
import sys
from pathlib import Path

import nltk
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import editing  # noqa: E402
from lcr import cache, claims, config, data, subtract  # noqa: E402
from lcr.metrics import auroc  # noqa: E402
from lcr.region_evidence import partition  # noqa: E402

COLA = ("textattack/roberta-base-CoLA", "3ccf3a400f2fa75ff257eac171047603ffbe84f1")
GPT2 = ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e")
BE, DET, AND = {"is", "are"}, {"a", "an", "the"}, {"and", "or"}


def lint(text: str) -> list[str]:
    ws = claims.words(text)
    tags, out = [t for _, t in nltk.pos_tag(ws)], []
    if not ws or ws[-1] in subtract.DANGLING:
        out.append("dangling end")
    if ws and ws[0] in AND | {"of", "with"} | BE:
        out.append("bad start")
    for (a, b), t in zip(zip(ws, ws[1:]), tags[1:]):
        if a == b:
            out.append(f"repeated {a}")
        elif a in DET and (b in BE | DET | AND | editing.PREPS - {"down", "over", "past", "inside", "outside", "near"} or t in ("VBZ", "VBP")):
            out.append(f"{a} {b}")
        elif a in AND | {"with", "of", "in", "on", "at", "wearing"} and b in (BE if a not in AND else set()) | AND | {"of"}:
            out.append(f"{a} {b}")
    if sum(t.startswith("NN") for t in tags) == 0:
        out.append("no noun")
    return out


def check_texts(n=1000):
    """(intact, broken): human captions of B_fit, and the same captions with only the head noun of an object phrase cut
    ("a man in a red is riding"). That is certainly broken, and it is how deleting a phrase goes wrong."""
    rng = np.random.default_rng(config.SEED)
    ids = [i for i in data.ids("B") if partition(i) == "fit"]
    good, cut = [], []
    for i in rng.choice(ids, n, replace=False):
        ws = claims.words(data.references(str(i))[int(rng.integers(5))])
        tags = [t for _, t in nltk.pos_tag(ws)]
        at = [c.index for c in claims.extract_from_words(ws) if c.index > 1 and tags[c.index - 1] in ("DT", "JJ")
              and not (c.index + 1 < len(ws) and tags[c.index + 1][:2] in ("NN", "JJ"))]
        if at:
            k = int(rng.choice(at))
            good.append(" ".join(ws)); cut.append(" ".join(ws[:k] + ws[k + 1:]))
    return good, cut


def race_texts():
    texts = set()
    for f in (config.CACHE / "pipeline").glob("coco_eval_cocodev*_*.json"):
        d = cache.load_json(f)
        if d["system"] == "B0" or d["system"][:2] in ("S-", "E-", "D-", "N-"):
            texts |= {" ".join(claims.words(t)) for t in d["captions"].values()}
    return texts


def score(texts, bs=64):
    """{text: [cola, gpt2]}; captions are given a capital and a full stop, as written English has."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
    dev, texts, out = config.device(), sorted(texts), {}
    form = lambda t: t[:1].upper() + t[1:].replace("tshirt", "t-shirt") + "."
    tok = AutoTokenizer.from_pretrained(COLA[0], revision=COLA[1])
    m = AutoModelForSequenceClassification.from_pretrained(COLA[0], revision=COLA[1]).to(dev).eval()
    with torch.no_grad():
        for s in range(0, len(texts), bs):
            x = tok([form(t) for t in texts[s:s + bs]], padding=True, return_tensors="pt").to(dev)
            for t, p in zip(texts[s:s + bs], m(**x).logits.softmax(-1)[:, 1].tolist()):       # GLUE: 1 = acceptable
                out[t] = [p]
        tok = AutoTokenizer.from_pretrained(GPT2[0], revision=GPT2[1]); tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(GPT2[0], revision=GPT2[1]).to(dev).eval()
        for s in range(0, len(texts), bs):
            x = tok([tok.eos_token + form(t) for t in texts[s:s + bs]], padding=True, return_tensors="pt").to(dev)
            lp = m(**x).logits.log_softmax(-1)[:, :-1].gather(2, x["input_ids"][:, 1:, None])[..., 0] * x["attention_mask"][:, 1:]
            for t, v in zip(texts[s:s + bs], (-lp.sum(1) / x["attention_mask"][:, 1:].sum(1)).tolist()):
                out[t].append(v)
    return out


def main():
    good, cut = check_texts()
    f = score(race_texts() | set(good) | set(cut))
    col = lambda ts, j: np.array([f[t][j] for t in ts])
    n = lambda ts: np.array([len(lint(t)) for t in ts], float)
    check = dict(pairs=len(good), cola=auroc(col(good, 0), col(cut, 0)), gpt2=auroc(-col(good, 1), -col(cut, 1)),
                 lint=auroc(-n(good), -n(cut)), lint_flags_intact=100 * float((n(good) > 0).mean()),
                 lint_flags_cut=100 * float((n(cut) > 0).mean()), note="AUROC intact vs cut; below 0.75 a measure decides nothing")
    cache.save_json(f, HERE / "out" / "fluency.json"); cache.save_json(check, HERE / "out" / "fluency_check.json")
    print(check)


if __name__ == "__main__":
    main()
