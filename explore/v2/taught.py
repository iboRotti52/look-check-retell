"""Version two, parts 1 and 3 together: the captioner that learned from the witness (teach.py) writes the drafts and all candidates; Check, Look and the gap repair as before.
    python explore/v2/taught.py items --name dpo                                  CPU: its drafts (draft_<name>.json) -> output/witness/chain_<name>/items.json
    python explore/v2/taught.py doubt | write | believe | infill --name dpo [--part k/n]     GPU, resumes"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), *(str(ROOT / d) for d in ("explore/learned", "explore/combined", "explore/zoom", "explore/cem", "scripts", ""))]
import infill as I  # noqa: E402

S, SOURCE = I.S, ROOT / "output/witness/v2"


def use(name):
    """All parts of one captioner live in folders of their own; "" is the captioner of version one."""
    S.OUT, I.OUT = ROOT / f"output/witness/chain{'_' + name if name else ''}", ROOT / f"output/witness/v2{'_' + name if name else ''}"; S.OUT.mkdir(parents=True, exist_ok=True); I.OUT.mkdir(parents=True, exist_ok=True)


def items(name):
    D = json.loads((SOURCE / f"draft_{name}.json").read_text()); R = {}
    for i, t in D.items():
        R.setdefault(i.rsplit("_", 1)[0], {})[i] = t
    (S.OUT / "items.json").write_text(json.dumps(R)); print({s: len(c) for s, c in R.items()})


def teach_writer(name):
    """Every Writer that is made from here on has the learned cross-attention."""
    import eye_system as Y
    import torch
    from lcr import config
    plain, W = Y.Writer, torch.load(config.CACHE / f"ckpt/teach_{name}.pt", map_location="cpu")

    def make():
        w = plain(); d = w.cap.model.text_decoder; miss = d.load_state_dict({k: v.float() for k, v in W.items()}, strict=False); assert not miss.unexpected_keys and all(torch.equal(dict(d.named_parameters())[k].float().cpu(), v.float()) for k, v in list(W.items())[:3]); return w
    Y.Writer = make


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("step", choices=("items", "doubt", "write", "believe", "infill", "again")); p.add_argument("--name", required=True); p.add_argument("--part", default="0/1"); a = p.parse_args(); use(a.name)
    if a.step == "items":
        items(a.name)
    else:
        from lcr import config
        config.require_frozen(*S.load(S.OUT / "items.json"))
        if a.step in ("write", "infill", "again"):
            teach_writer(a.name)
        if a.step in ("infill", "again"):
            a.names = list(S.load(S.OUT / "items.json")); a.again = a.step == "again"; I.run(a)
        else:
            getattr(S, a.step)(a)
