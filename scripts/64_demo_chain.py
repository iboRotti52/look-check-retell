"""Live demonstration of the plain chain (explore/learned/witness_system.py, explore/v2/infill.py) on photographs of your own: draft -> Check -> Look -> Retell in two ways -> Check again. Needs a GPU with about 22 GB (Colab L4 or A100).

    python scripts/64_demo_chain.py photo.jpg [more.jpg ...] [--out output/demo_chain] [--first]      # --first: version one, which only writes on from the doubted word
Every step is printed as it happens and drawn into <name>.png. No reference caption, no cached feature. The code of the frozen system is called, not copied."""
import argparse
import json
import sys
import textwrap
import time
from pathlib import Path

import _common  # noqa: F401
import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / d) for d in ("explore/v2", "explore/learned", "explore/combined", "explore/zoom", "explore/cem")]
import infill as G  # noqa: E402
import witness_system as S  # noqa: E402
from lcr import claims, data  # noqa: E402

norm = lambda t: " ".join(claims.words(t)); say = lambda *a: print(*a, flush=True)


class Step:
    part, names, again = "0/1", ["demo"], False


def draw(im, r, out):
    W, H = im.size; f, (a, b) = plt.subplots(1, 2, figsize=(12.8, 7.2), gridspec_kw=dict(width_ratios=[1.15, 1])); a.imshow(im); a.axis("off"); b.axis("off"); b.set_xlim(0, 1); b.set_ylim(0, 1)
    if r["box"]:
        x0, y0, x1, y1 = r["box"]; a.add_patch(plt.Rectangle((x0 * W, y0 * H), (x1 - x0) * W, (y1 - y0) * H, fill=False, ec="#00a0e0", lw=4)); a.text(x0 * W, max(y0 * H - 6, 12), f"Look: {r['word']}", color="white", fontsize=14, bbox=dict(fc="#00a0e0", ec="none", pad=3))
    y = .97
    for head, text, c in (("1  Draft (BLIP, tuned on Flickr8k)", r["draft"], "#333333"), ("2  Check: is every detail right?", f"P(no) = {r['p_no']:.2f}  ->  " + (f"doubts \"{r['word']}\"" if r["doubted"] else "believed, the draft stays"), "#b02020" if r["doubted"] else "#107030"), *((("3  Look and Retell: writes on from the word", r["close"] or "no new sentence from this place", "#0070a0"), *((("    or changes only the word", r["gap"], "#0070a0"),) if r["gap"] else ()), ("4  Check again", f"{r['believed']} of {r['asked']} candidates are believed", "#b02020")) if r["doubted"] else ()), ("Final caption", r["final"], "#107030")):
        b.text(0, y, head, fontsize=15, weight="bold", va="top"); t = textwrap.fill(text, 44); b.text(0, y - .055, t, fontsize=17, color=c, va="top"); y -= .125 + .055 * t.count("\n") + .02
    f.tight_layout(); f.savefig(out, dpi=150); plt.close(f)


def main():
    p = argparse.ArgumentParser(); p.add_argument("photos", nargs="+", type=Path); p.add_argument("--out", type=Path, default=ROOT / "output/demo_chain"); p.add_argument("--first", action="store_true"); a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True); S.OUT = a.out / "parts"; S.OUT.mkdir(exist_ok=True); G.OUT = S.OUT; [f.unlink() for f in S.OUT.glob("*.json")]
    I = {f"live_{k:04d}": ImageOps.exif_transpose(Image.open(f)).convert("RGB") for k, f in enumerate(a.photos)}; data.load_image = lambda i: I[i]
    import eye_system as Y
    say("loading the captioner"); writer = Y.Writer(); cap = writer.cap; Y.Writer = lambda: writer; D = {}
    for i in I:
        with torch.no_grad():
            D[i] = norm(cap.decode(cap.generate(writer.image(i)[1]))[0])
    say("loading the witness"); W = S.Witness(); S.Witness = lambda: W; (S.OUT / "items.json").write_text(json.dumps(dict(demo=D))); t0 = time.time(); S.doubt(Step); S.write(Step); S.believe(Step); a.first or G.run(Step); R, N = (S.rows("demo"), {}) if a.first else (G.rows("demo"), G.parts("infill")); R["final"] = R["chain" if a.first else "union"]; Q, V, B = S.merged("doubt"), S.merged("write"), S.merged("believe")
    for i, f in zip(I, a.photos):
        k = f"{i}|{D[i]}"; d, v = Q[k], V.get(k); ask = [B[f"{i}|{t}"] < 0 for t in S.asked(k, v)] if v else []; at = v and v["at"]; r = dict(photo=f.name, draft=D[i], p_no=1 / (1 + 2.718281828 ** -d["wrong"]), doubted=d["wrong"] > 0, word=D[i].split()[at] if at is not None else None, box=v and v["box"], close=v and v["edits"]["re_look"], asked=len(ask), believed=sum(ask), final=R["final"][i], gap=(N.get(k) or {}).get("final"))
        say(f"\n=== {f.name}\n1 draft   {r['draft']}\n2 check   P(no) = {r['p_no']:.2f}" + (f", doubts '{r['word']}'\n3 look    box {[round(x, 2) for x in r['box']] if r['box'] else None}\n  retell  {r['close']}\n  or      {r['gap']}\n4 check   {r['believed']} of {r['asked']} candidates believed" if r["doubted"] else ", believed") + f"\n  FINAL   {r['final']}"); draw(I[i], r, a.out / f"{f.stem}.png"); (a.out / f"{f.stem}.json").write_text(json.dumps(r, indent=1))
    say(f"\n{len(I)} photographs in {time.time() - t0:.0f} s after loading; pictures in {a.out}")


if __name__ == "__main__":
    main()
