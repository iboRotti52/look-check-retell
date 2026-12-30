"""Live demonstration of the main system, word by word (explore/v3/placed.py), on photographs of your own: draft -> Look finds the place of every word -> Check asks about each word at its place -> Retell repairs from the most doubtful word -> Check reads the result. Needs a GPU with about 22 GB (Colab L4 or A100).

    python scripts/64_demo_chain.py photo.jpg [more.jpg ...] [--out output/demo_chain]
Every step is printed as it happens and drawn into <name>.png. No reference caption, no cached feature. The code of the frozen system is called, not copied."""
import argparse
import hashlib
import json
import sys
import textwrap
import time
from pathlib import Path

import _common  # noqa: F401
import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / d) for d in ("explore/v3", "explore/v2", "explore/learned", "explore/combined", "explore/zoom", "explore/cem")]
import placed as P  # noqa: E402
from lcr import claims, data  # noqa: E402

S, G = P.S, P.I; norm = lambda t: " ".join(claims.words(t)); say = lambda *a: print(*a, flush=True); BLUE, RED, GREEN = "#0070a0", "#b02020", "#107030"


class Step:
    part, names, again, arm, objects = "0/1", ["demo"], False, "both", False


def draw(im, r, out):
    W, H = im.size; f, (a, b) = plt.subplots(1, 2, figsize=(12.8, 7.2), gridspec_kw=dict(width_ratios=[1.1, 1])); a.imshow(im); a.axis("off"); b.axis("off"); b.set_xlim(0, 1); b.set_ylim(0, 1)
    top = max(r["words"], key=lambda w: w["doubt"], default=None)
    for w in r["words"]:
        x0, y0, x1, y1 = w["box"]; hot = r["doubted"] and w is top; a.add_patch(plt.Rectangle((x0 * W, y0 * H), (x1 - x0) * W, (y1 - y0) * H, fill=False, ec=RED if hot else BLUE, lw=4 if hot else 1.2, alpha=1 if hot else .7))
        if hot:
            a.text(x0 * W + 4, max(y0 * H - 6, 14), f"Look: {w['word']}", color="white", fontsize=14, bbox=dict(fc=RED, ec="none", pad=3))
    y = .98

    def line(head, text="", c="#333333", size=16):
        nonlocal y
        if head:
            b.text(0, y, head, fontsize=14, weight="bold", va="top"); y -= .05
        if text:
            t = textwrap.fill(text, 40 if size > 16 else 46); b.text(0, y, t, fontsize=size, color=c, va="top"); y -= .05 * (1 + t.count("\n")) + .025
    line("1  Draft (BLIP, tuned on Flickr8k)", r["draft"]); line(f"2  Look and Check: is each word right at its place?"); h = min(.045, .34 / max(len(r["words"]), 1))
    for w in r["words"]:
        d = w["doubt"]; c = RED if d > P.TAU else "#7a9ab0"; b.text(.02, y - h / 2, w["word"], fontsize=13, va="center", color=c if d > P.TAU else "#333333"); x = min(max((d + 25) / 50, .01), 1); b.barh(y - h / 2, .6 * x, h * .6, left=.3, color=c); b.text(.99, y - h / 2, f"{d:+.1f}", fontsize=11, va="center", ha="right", color=c if d > P.TAU else "#333333"); y -= h
    b.plot([.3 + .6 * (P.TAU + 25) / 50] * 2, [y, y + h * len(r["words"])], color="#333333", lw=1, ls="--"); b.text(.3 + .6 * (P.TAU + 25) / 50, y - .004, f"doubted above {P.TAU:.0f}", fontsize=9, ha="center", va="top"); y -= .045
    if r["doubted"]:
        line(f"3  Retell from \"{r['word']}\"", "writes on: " + (r["close"] or "nothing new"), BLUE, 14); y += .02
        if r["gap"]:
            line("", "changes the word: " + r["gap"], BLUE, 14); y += .02
        line("4  Check reads the candidates", f"{r['believed']} of {r['asked']} are believed", size=14)
    line("Final caption", r["final"], GREEN, 18); f.tight_layout(); f.savefig(out, dpi=150); plt.close(f)


READY, whole_batches = {}, S.loop
S.loop = lambda D, f, step, bs: whole_batches(D, f, step, min(bs, 8))      # smaller batches than in the test, so that a 22 GB card is enough


def load():
    """Both models, once per session."""
    if not READY:
        import eye_system as Y
        say("loading the captioner"); writer = Y.Writer(); Y.Writer = lambda: writer; say("loading the witness"); W = S.Witness(); S.Witness = lambda: W; READY["writer"] = writer
    return READY["writer"]


def small(f):
    """At most 640 pixels a side, like the COCO and Flickr8k pictures of the test; a phone photograph would not fit in memory."""
    im = ImageOps.exif_transpose(Image.open(f)).convert("RGB"); im.thumbnail((640, 640)); return im


def run(photos, out=ROOT / "output/demo_chain"):
    """The whole chain on these photographs; returns the drawings. The draws are seeded by the content of the file: the same photograph gives the same captions again on the same GPU."""
    photos, out, writer = [Path(f) for f in photos], Path(out), load(); cap = writer.cap; S.OUT = G.OUT = out / "parts"; S.OUT.mkdir(parents=True, exist_ok=True); [f.unlink() for f in S.OUT.glob("*.json")]; D, made = {}, []
    I = {f"live_{int(hashlib.sha1(f.read_bytes()).hexdigest(), 16) % 10**9}": small(f) for f in photos}; data.load_image = lambda i: I[i]
    for i in I:
        with torch.no_grad():
            D[i] = norm(cap.decode(cap.generate(writer.image(i)[1]))[0])
    (S.OUT / "items.json").write_text(json.dumps(dict(demo=D))); t0 = time.time()
    P.places(Step); P.ask(Step); P.doubt(Step); S.write(Step); S.believe(Step); G.run(Step); R, N, Q, V, B, L = G.rows("demo")["union"], G.parts("infill"), S.merged("doubt"), S.merged("write"), S.merged("believe"), S.merged("places")
    for i, f in zip(I, photos):
        k, ws = f"{i}|{D[i]}", D[i].split(); d, v, n = Q[k], V.get(k), N.get(k) or dict(rounds=[], final=None); words = [dict(word=ws[int(j)], doubt=x, box=L[k][j]["look"]) for j, x in sorted(d["words"].items(), key=lambda x: int(x[0]))]
        seen = {t: B[f"{i}|{t}"] < 0 for t in S.asked(k, v)} if v else {}; seen |= {t: x < 0 for r in n["rounds"] for t, x in r["wrong"].items()}; r = dict(photo=f.name, draft=D[i], words=words, doubted=d["wrong"] > 0, word=max(words, key=lambda w: w["doubt"])["word"] if words else None, close=v and v["edits"]["re_look"], gap=n["final"], asked=len(seen), believed=sum(seen.values()), final=R[i])
        say(f"\n=== {f.name}\n1 draft    {r['draft']}\n2 look and check: " + ", ".join(f"{w['word']} {w['doubt']:+.1f}" for w in words) + (f"\n3 retell from '{r['word']}'\n   writes on         {r['close']}\n   changes the word  {r['gap']}\n4 check    {r['believed']} of {r['asked']} candidates believed" if r["doubted"] else "\n   every word is believed") + f"\n  FINAL    {r['final']}"); draw(I[i], r, out / f"{f.stem}.png"); made.append(out / f"{f.stem}.png"); (out / f"{f.stem}.json").write_text(json.dumps(r, indent=1))
    say(f"\n{len(I)} photographs in {time.time() - t0:.0f} s after loading; pictures in {out}")
    return made


def main():
    p = argparse.ArgumentParser(); p.add_argument("photos", nargs="+", type=Path); p.add_argument("--out", type=Path, default=ROOT / "output/demo_chain"); a = p.parse_args(); run(a.photos, a.out)


if __name__ == "__main__":
    main()
