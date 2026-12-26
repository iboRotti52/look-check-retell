"""Live demonstration: an image file in, draft -> Look -> Check -> Retell -> re-check out. No cached features, no references.

    python scripts/54_demo.py run photo.jpg [more.jpg ...] [--pathway ours_cem_lcr4] [--pause 1]
    python scripts/54_demo.py render output/demo/photo.json photo.jpg   # redraw the figure without any model
    python scripts/54_demo.py select [--system LCR-A] [--export 6]   # half-B images whose caption Retell changes (CPU)
    python scripts/54_demo.py verify [--n 4]                    # live path against the cached, evaluated path
    python scripts/54_demo.py average-image                     # null image of the captioner signals, once (CPU)

`run` writes <name>.png, <name>.pdf (1920x1080 layout) and <name>.json to output/demo. The logic is in lcr/live.py.
Images taken from Flickr8k, and figures made from them, must not be committed.
"""
import argparse
import gc
import os
import resource
import runpy
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import torch

from _common import C, plt
from lcr import cache, claims, config, data, guided, live, trust
from lcr.region_evidence import RegionChecker, partition

OUT = config.ROOT / "output" / "demo"
P = config.CACHE / "pipeline"
TRUST = config.RESULTS / "retell_trust.json"
#            colour, line style, words
ACTIONS = {"keep": (C["green"], "-", "KEEP"), "keep_elsewhere": (C["blue"], "--", "KEEP, seen elsewhere"),
           "replace": (C["orange"], "-", "REPLACE"), "remove": (C["red"], "-", "REMOVE"),
           "skip": (C["grey"], ":", "NO DECISION")}
STATUS = {"no_contradiction": "nothing to correct: no claim to act on, the draft is the output",
          "rejected": "proposal rejected by the re-check, the draft is kept",
          "no_safe_cut": "doubted, but no whole phrase can leave the sentence: the draft is kept",
          "same_words": "regenerated, but the words are the same as the draft", "changed": "caption changed"}


def decision(c):
    text = ACTIONS[c["action"]][2]
    return f"{text} with {c['substitute']}" if c["action"] == "replace" else text


def evidence_text(c):
    if c["kind"] == "person":
        return "no region" if c["person_score"] is None else f"p = {c['person_score']:.2f}, needs 0.20"
    return "no threshold" if c["margin"] is None else f"{c['margin']:+.2f} vs. threshold"


def arbiter_text(c):
    """LCR-A's view of one claim; it only ever holds back an instruction of Check."""
    if c["p_supported"] is None:
        return "not judged"
    p = f"P(supported) = {c['p_supported']:.2f}"
    if c["action"] in ("replace", "remove"):
        p += ", acts" if c["arbitrated"] == c["action"] else ", holds back"
    return p


def status_text(s):
    text = STATUS[s["status"]]
    if s.get("note"):
        text = ("caption changed" if s["status"] == "changed" else "same words as the draft") + "; " + s["note"]
    elif s["status"] == "changed":
        text += " and accepted by the re-check" if s["recheck"] is not None else ": the phrase was taken out, nothing was added"
    return text


# ------------------------------------------------------------------------------------------ terminal
COLOUR = sys.stdout.isatty() and "NO_COLOR" not in os.environ
CODE = dict(bold=1, dim=2, red=31, green=32, yellow=33, blue=34)
TINT = dict(keep="green", keep_elsewhere="blue", replace="yellow", remove="red", skip="dim")


def ink(text, *styles):
    return "".join(f"\033[{CODE[s]}m" for s in styles) + str(text) + "\033[0m" if COLOUR and styles else str(text)


def marked(words, style, brackets):
    return " ".join(ink(brackets[0] + w + brackets[1], style, "bold") if ch else w for w, ch in words)


class Printer:
    def __init__(self, pause=0.0):
        self.pause = pause

    def head(self, text):
        time.sleep(self.pause)
        print("\n" + ink(text, "bold"), flush=True)

    def __call__(self, name, t):
        getattr(self, name, None)(t) if name in ("draft", "look", "check") else self.system(name, t)
        sys.stdout.flush()

    def draft(self, t):
        self.head("1  Draft (BLIP, decoder fine-tuned on half A)")
        print(f"   {t['draft']}")
        print(f"   object words: {', '.join(c['word'] for c in t['claims']) or 'none, so there is nothing to check'}")

    def look(self, t):
        self.head("2  Look: where the decoder attended when it wrote each word")
        for c in t["claims"]:
            a = np.array(c["attention"]); y, x = np.unravel_index(a.argmax(), a.shape)
            box = "no region" if not c["box"] else "box x {:.2f}-{:.2f}, y {:.2f}-{:.2f}".format(*np.array(c["box"])[[0, 2, 1, 3]])
            print(f"   {c['word']:<12} peak at ({(x + .5) / a.shape[1]:.2f}, {(y + .5) / a.shape[0]:.2f})   {box} [{c['box_source']}]")

    def check(self, t):
        self.head("3  Check (S4): is each word supported by the detector's evidence?")
        for c in t["claims"]:
            print(f"   {c['word']:<12} {ink(f'{decision(c):<24}', TINT[c['action']], 'bold')} {evidence_text(c):<24} "
                  f"{ink(c['reason'].replace('_', ' '), 'dim')}")

    def system(self, name, t):
        s = t["systems"][name]
        what = {"LCR-G": "act on every contradiction", "LCR-A": "act only where P(supported) < 0.5",
                "LCR-S": "take the contradicted phrase out, write nothing new"}.get(name, "trained pathway")
        self.head(f"{3 + list(t['systems']).index(name) + 1}  Retell, {name}: {what}")
        if name == "LCR-A":
            for c in t["claims"]:
                if c["action"] in ("replace", "remove"):
                    print(f"   {c['word']:<12} {arbiter_text(c)}")
        if s.get("flagged"):
            print(f"   doubted      {', '.join(s['flagged'])}")
        if s["plan"]:
            p = s["plan"]
            print(f"   kept prefix  \"{p['prefix']}\"   banned: {', '.join(p['banned'])}")
        if s["proposal"] is not None:
            print(f"   proposal     {s['proposal']}")
            print("   re-check     " + (", ".join(f"{c['word']}: {ink(decision(c), TINT[c['action']])}" for c in s["recheck"])
                                        or "no object words"))
        print(f"   {ink(status_text(s), 'bold')}")
        if s["status"] == "changed":
            a, b = live.word_changes(t["draft"], s["final"])
            print(f"   draft  {marked(a, 'red', '[]')}\n   final  {marked(b, 'green', '{}')}")
        else:
            print(f"   final  {s['final']}")


# ------------------------------------------------------------------------------------------ figure
W, H = 12.8, 7.2
INK, MUTED = C["black"], "#5F5F5F"


def draw(t, image, path):
    """1920x1080: input | evidence boxes | decisions, attention per claim, draft and outputs with changed words marked."""
    cl = t["claims"]
    img = np.asarray(image.convert("RGB")); h, w = img.shape[:2]
    with plt.rc_context({"font.family": "sans-serif", "savefig.bbox": "standard", "axes.grid": False}):
        fig = plt.figure(figsize=(W, H), dpi=150, facecolor="white")

        def text(x, y, s, size=9, **kw):
            return fig.text(x / W, 1 - y / H, s, fontsize=size, **{"color": INK, "va": "baseline", **kw})

        def panel(x, y, bw, bh):
            """Axes showing the whole image inside a (bw, bh) box, top-left aligned; returns (axes, width, height)."""
            k = min(bw / w, bh / h)
            ax = fig.add_axes([x / W, 1 - (y + h * k) / H, w * k / W, h * k / H]); ax.set_axis_off()
            return ax, w * k, h * k

        text(.35, .42, "Look, Check, Retell", 15, weight="bold")
        text(W - .35, .42, textwrap.shorten(t.get("name", t["id"]), 60), 9, color=MUTED, ha="right")

        # --- input and evidence
        text(.35, .8, "Input", 10, weight="bold"); text(4.2, .8, "Check: evidence boxes", 10, weight="bold")
        for x in (.35, 4.2):
            ax, pw, ph = panel(x, .92, 3.65, 2.75)
            ax.imshow(img, extent=(0, 1, 1, 0), aspect="auto")
        taken = []
        for i, c in enumerate(cl):
            if not c["box"]:
                continue
            col, ls, _ = ACTIONS[c["action"]]
            x0, y0, x1, y1 = c["box"]
            dx, dy = .016 * i / pw, .016 * i / ph                    # nested boxes stay visible when they coincide
            xy, bw, bh = (x0 + dx, y0 + dy), max(x1 - x0 - 2 * dx, .01), max(y1 - y0 - 2 * dy, .01)
            ax.add_patch(plt.Rectangle(xy, bw, bh, fill=False, ec="white", lw=3.6))
            ax.add_patch(plt.Rectangle(xy, bw, bh, fill=False, ec=col, lw=2, ls=ls))
            bx, by = np.clip(x0 + .1 / pw, .1 / pw, 1 - .1 / pw), np.clip(y0 + .1 / ph, .1 / ph, 1 - .1 / ph)
            while any(abs(bx - u) * pw < .2 and abs(by - v) * ph < .2 for u, v in taken) and bx < 1 - .3 / pw:
                bx += .21 / pw
            taken.append((bx, by))
            ax.text(bx, by, str(i + 1), color="white", fontsize=8, weight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.25", fc=col, ec="white", lw=.8), zorder=5)

        # --- decisions
        tx = 8.1
        text(tx, .8, "Decision per object word", 10, weight="bold")
        rh = min(.55, 2.6 / max(len(cl), 1))
        for i, c in enumerate(cl):
            y = 1.15 + i * rh
            col = ACTIONS[c["action"]][0]
            text(tx + .1, y, str(i + 1), 8, color="white", weight="bold", ha="center",
                 bbox=dict(boxstyle="circle,pad=0.25", fc=col, ec="none"))
            text(tx + .32, y, c["word"], 10, weight="bold")
            text(tx + 1.4, y, decision(c), 10)
            text(tx + 1.4, y + min(.19, .43 * rh), f"{evidence_text(c)};  {arbiter_text(c)}", 7.5, color=MUTED)
        if not cl:
            text(tx, 1.15, "The draft names no object of the vocabulary.", 10)
        else:
            text(tx, 3.84, "Score: best box in the image minus class threshold. Boxes: where Look sent Check"
                 + ("\n(dashed: the word was found outside its box)." if any(c["action"] == "keep_elsewhere" for c in cl) else "."),
                 7, color=MUTED, va="top")

        # --- attention
        ty = 4.02
        text(.35, ty, "Look: decoder attention when each word was written", 10, weight="bold")
        shown = cl[:8]
        slot = (W - .7) / max(len(shown), 5)
        grey = np.repeat(img.mean(2, keepdims=True), 3, 2) / 255 * .75 + .25
        for i, c in enumerate(shown):
            ax, pw, _ = panel(.35 + i * slot, ty + .32, slot - .15, 1.2)
            ax.imshow(grey, extent=(0, 1, 1, 0), aspect="auto")
            a = np.array(c["attention"]); a = a / max(a.max(), 1e-12)
            over = np.zeros((*a.shape, 4)); over[..., :3] = plt.matplotlib.colors.to_rgb(C["red"]); over[..., 3] = .85 * a
            ax.imshow(over, extent=(0, 1, 1, 0), aspect="auto", interpolation="nearest")
            ax.set(xlim=(0, 1), ylim=(1, 0))
            text(.35 + i * slot, ty + .25, f"{i + 1}  {c['word']}", 9)
        if len(cl) > len(shown):
            text(W - .35, ty, f"+{len(cl) - len(shown)} more in the JSON trace", 8, color=MUTED, ha="right")

        # --- captions
        renderer = fig.canvas.get_renderer()

        def sentence(x, y, words, added, size=11):
            """Word by word; a changed word is tinted and struck through (draft) or underlined (output)."""
            line = " ".join(k for k, _ in words)
            probe = text(x, y, line, size); wide = probe.get_window_extent(renderer).width / fig.dpi; probe.remove()
            size *= min(1, (W - .35 - x) / max(wide, 1e-6))
            probe = text(x, y, "n n", size); gap = probe.get_window_extent(renderer).width / fig.dpi; probe.remove()
            probe = text(x, y, "nn", size); gap -= probe.get_window_extent(renderer).width / fig.dpi; probe.remove()
            for k, ch in words:
                a = text(x, y, k, size, zorder=3)
                wide = a.get_window_extent(renderer).width / fig.dpi
                if ch:
                    col, tint = (C["green"], "#D5F0E6") if added else (C["red"], "#FBE0D0")
                    fig.patches.append(plt.Rectangle(((x - .02) / W, 1 - (y + .05) / H), (wide + .04) / W, .19 / H,
                                                     fc=tint, ec="none", transform=fig.transFigure, figure=fig, zorder=1))
                    ly = y + .035 if added else y - .045
                    fig.lines.append(plt.Line2D([x / W, (x + wide) / W], [1 - ly / H] * 2, color=col, lw=1.4,
                                                transform=fig.transFigure, figure=fig, zorder=4))
                x += wide + gap

        systems = t["systems"]
        changed = [(k, s) for k, s in systems.items() if s["status"] == "changed"]
        y, cx = 5.92, 1.75
        fig.lines.append(plt.Line2D([.35 / W, 1 - .35 / W], [1 - (y - .25) / H] * 2, color="#CCCCCC", lw=.8,
                                    transform=fig.transFigure, figure=fig))
        text(.35, y, "Draft", 10, weight="bold")
        # the draft is marked against the first system that changed it; every output is marked against the draft
        sentence(cx, y, live.word_changes(t["draft"], changed[0][1]["final"] if changed else t["draft"])[0], False)
        if len({s["final"] for _, s in changed}) > 1:
            text(cx, y + .155, f"struck through: words changed by {changed[0][0]}", 7.5, color=MUTED)
        dy = min(.42, 1.0 / max(len(systems), 1))
        for k, (name, s) in enumerate(systems.items()):
            yy = y + .34 + k * dy
            text(.35, yy, textwrap.shorten(name, 18, placeholder="..."), 10, weight="bold")
            sentence(cx, yy, live.word_changes(t["draft"], s["final"])[1], True)
            note = status_text(s) + (f': "{s["proposal"]}"' if s["status"] == "rejected" else "")
            text(cx, yy + .15, textwrap.shorten(note, 165, placeholder=" ..."), 7.5, color=MUTED)
        for ext in ("png", "pdf"):
            fig.savefig(f"{path}.{ext}", dpi=150)
        plt.close(fig)


# ------------------------------------------------------------------------------------------ models
def release(*_):
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def detect(images):
    """The detector runs first and is freed before BLIP is loaded: its proposals do not depend on the caption."""
    from lcr.check import Detector
    print("loading OWLv2 ...", flush=True)
    det = Detector()
    for x in images:
        x.detect(det)
        print(f"   {x.name}: {len(x.prop['objectness'])} class-agnostic proposals", flush=True)
    del det
    release()


def captioner():
    from lcr.captioner import Captioner
    print("loading BLIP ...", flush=True)
    return Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt"))


def trained_pathway(cap, name):
    from lcr import retell
    ckpt = config.CACHE / "ckpt" / f"retell_{name}_A.pt"
    checker, side = RegionChecker.load(), ckpt.with_suffix(".json")
    if side.exists() and cache.load_json(side).get("bundle_id") != checker.bundle["id"]:
        raise ValueError(f"{ckpt.name} was trained on a different Check bundle")
    trainer = runpy.run_path(str(config.ROOT / "scripts" / "06_train_retell.py"), run_name="retell_train")
    pathway = retell.RetellPathway(cap.model).to(cap.dev).install(cap.model.text_decoder)
    retell.load_pathway_state(pathway, torch.load(ckpt, map_location=cap.dev)).eval()
    return live.Trained(name, pathway, trainer, checker.queries)


def memory():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20)
    gpu = f", MPS now {torch.mps.driver_allocated_memory() / 2**30:.1f} GB" if torch.backends.mps.is_available() else ""
    return f"peak process memory {peak:.1f} GB{gpu}"


# ------------------------------------------------------------------------------------------ commands
def cmd_run(a):
    images = [live.LiveImage.from_file(f) for f in a.images]
    detect(images)
    cap = captioner()
    for x in images:
        x.encode(cap)
    null, model, sam = live.average_image(), cache.load_json(TRUST), live.LazySam(cap.dev)
    trained = trained_pathway(cap, a.pathway) if a.pathway else None
    stems = []
    for x in images:                                              # two inputs may share a file name
        s = Path(x.name).stem
        stems.append(s if s not in stems else f"{s}_{len(stems)}")
    with live.mount(images) as ids:
        for iid, x, stem in zip(ids, images, stems):
            print("\n" + ink(f"=== {x.name} ({x.image.width}x{x.image.height}) ===", "bold"))
            t = live.run_image(cap, iid, null=null, trust_model=model, sam=sam, trained=trained, step=Printer(a.pause))
            t.update(name=x.name, sha256=x.sha256, device=str(cap.dev), pathway=a.pathway,
                     source="computed live from the image file; no cached features, no reference captions")
            cache.save_json(t, a.out / f"{stem}.json")
            draw(t, x.image, a.out / stem)
            print(f"\n   -> {a.out / stem}.png, .pdf, .json")
    print("\n" + memory())


def cmd_render(a):
    t = cache.load_json(a.trace)
    x = live.LiveImage.from_file(a.image)
    if x.sha256 != t["sha256"]:
        raise SystemExit(f"{a.image} is not the image this trace was made from")
    draw(t, x.image, a.trace.with_suffix(""))
    print("->", a.trace.with_suffix(".png"))


def candidates(system):
    """Half-B rows on which `system` tried to change the caption, with the outcome by the automatic reference proxy."""
    rows = cache.load_json(P / "A_B_lcr4.json")
    saved = P / f"retell_eval_B_cal_{system}.json"
    caps = cache.load_json(saved)["captions"] if saved.exists() else None
    if caps is not None:
        rows = [r for r in rows if r["id"] in caps]
    if system == "LCR-A":
        sig, model = cache.load_json(P / "A_B_look4_capsig.json"), cache.load_json(TRUST)
    out = []
    for r in rows:
        view = trust.arbitrate(r, sig[r["id"]], model) if system == "LCR-A" else r
        plan = guided.plan(view) if system in ("LCR-G", "LCR-A") else None
        final = caps[r["id"]] if caps is not None else None
        if plan is None and (final is None or live.same_words(final, r["draft"])):
            continue
        refs = data.references(r["id"])
        present = claims.reference_classes(refs)
        kind = "planned" if final is None else live.outcome(r, final, present)
        if kind == "unchanged":
            kind = "kept draft"
        out.append(dict(id=r["id"], partition=partition(r["id"]), outcome=kind, draft=r["draft"], final=final,
                        plan=plan, references=refs))
    return out, caps is not None


def cmd_select(a):
    found, evaluated = candidates(a.system)
    if not evaluated:
        print(f"retell_eval_B_cal_{a.system}.json does not exist yet (scripts/53): these images have an edit planned, "
              "its result is unknown. Listed from all of half B.")
        if a.system not in ("LCR-G", "LCR-A"):
            raise SystemExit("a trained system has no plan; evaluate it first")
    print("Outcome = automatic proxy from the reference captions, not a human judgement. Look at the image before calling "
          "an example a success or a failure.\n")
    groups = {}
    for x in found:
        groups.setdefault(x["outcome"], []).append(x)
    order = [k for k in ("repair", "loss", "mixed", "neutral", "kept draft", "planned") if k in groups]
    print(f"{a.system}: " + ", ".join(f"{k} {len(groups[k])}" for k in order) + "\n")
    for k in order:
        print(ink(k.upper(), "bold"))
        for x in groups[k][:a.n]:
            p = x["plan"]
            edit = "" if p is None else f"   [{p['action']} {p['claim']}{' -> ' + p['substitute'] if p['substitute'] else ''}]"
            print(f"  {x['id']}{edit}\n     draft {x['draft']}")
            if x["final"] is not None:
                print(f"     final {x['final']}")
    cache.save_json(found, a.out / f"candidates_{a.system}.json")
    print("\nall, with references ->", a.out / f"candidates_{a.system}.json")
    chosen = a.ids or [groups[k][i]["id"] for i in range(a.export) for k in order if i < len(groups[k])][:a.export]
    for iid in chosen:
        if iid not in set(data.ids("B")):
            raise SystemExit(f"{iid} is not a half-B image")
        print("input file ->", export(iid, a.out / "inputs"))


def export(iid, folder):
    """The image's original bytes, so that the live run decodes exactly the pixels the cache was made from."""
    split, i = data.parse_id(iid)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{iid}.jpg"
    path.write_bytes(data._frame(split).iloc[i]["image"]["bytes"])
    return path


def view_of(row, sig):
    """Trace of a stored record: decisions only (maps and Retell outputs are not stored with it)."""
    return dict(draft=row["draft"], systems={}, claims=[live.claim_view(c, None, sig.get(c["cls"])) for c in row["claims"]])


def cmd_verify(a):
    """Three comparisons per half-B image. memory: cached features served through live.mount, must equal the disk path.
    live: features recomputed from the image file. stored: the records and signals the evaluation used."""
    rows = [r for r in cache.load_json(P / "A_B_lcr4.json") if partition(r["id"]) == "cal"]
    edits = [r for r in rows if guided.plan(r)]
    pick = edits[:(a.n + 1) // 2] + [r for r in rows if not guided.plan(r)][:a.n // 2]
    sig = cache.load_json(P / "A_B_look4_capsig.json")
    saved = {s: cache.load_json(f)["captions"] for s in ("LCR-G", "LCR-A") if (f := P / f"retell_eval_B_cal_{s}.json").exists()}
    fresh = [live.LiveImage.from_file(export(r["id"], a.out / "inputs")) for r in pick]
    detect(fresh)
    cap = captioner()
    for x in fresh:
        x.encode(cap)
    null, model, sam = live.average_image(), cache.load_json(TRUST), live.LazySam(cap.dev)
    owl, mm = cache.OwlCache("train"), cache.open_blip("train")
    memory_images = []
    for r in pick:
        i = data.parse_id(r["id"])[1]
        memory_images.append(live.LiveImage(r["id"], data.load_image(r["id"]), "", np.array(mm[i]),
                                            {f: v.copy() for f, v in owl[i].items()}))   # copies: free the split
    del owl
    report, ok = [], True
    with live.mount(fresh + memory_images) as ids:
        go = lambda iid: live.run_image(cap, iid, null=null, trust_model=model, sam=sam)
        for k, r in enumerate(pick):
            disk, mem, new = go(r["id"]), go(ids[len(pick) + k]), go(ids[k])
            stored = view_of(r, sig[r["id"]])
            stored["systems"] = {s: dict(final=g[r["id"]]) for s, g in saved.items()}
            res = dict(id=r["id"], memory=live.compare(disk, mem, score_tol=1e-5, min_iou=1 - 1e-6),
                       live=live.compare(disk, new, score_tol=a.score_tol, min_iou=a.min_iou),
                       stored=live.compare(stored, new, score_tol=a.score_tol, min_iou=a.min_iou))
            report.append(res)
            print(f"\n{r['id']}  {r['draft']}")
            for arm in ("memory", "live", "stored"):
                c = res[arm]; ok &= c["ok"]
                print(f"   {arm:<7} {ink('same', 'green') if c['ok'] else ink('DIFFERENT', 'red', 'bold')}   score drift "
                      f"{c['max_score_drift']:.2g}, box IoU {c['min_box_iou']:.3f}, attention TV {c['max_attention_tv']:.2g}")
                for d in c["differences"]:
                    print("           " + d)
    cache.save_json(dict(ok=ok, device=str(cap.dev), score_tol=a.score_tol, min_iou=a.min_iou,
                         saved_retell_outputs_compared=sorted(saved), images=report), a.out / "verify.json")
    print(f"\n{'all paths agree' if ok else 'THE PATHS DIFFER'} on {len(pick)} images -> {a.out / 'verify.json'}\n{memory()}")
    raise SystemExit(0 if ok else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run"); s.set_defaults(go=cmd_run)
    s.add_argument("images", nargs="+", type=Path)
    s.add_argument("--pathway", help="trained checkpoint by name, e.g. ours_cem_lcr4 (retell_<name>_A.pt)")
    s.add_argument("--pause", type=float, default=0.0, help="seconds to wait before each step, for screen recording")
    s = sub.add_parser("render"); s.set_defaults(go=cmd_render)
    s.add_argument("trace", type=Path); s.add_argument("image", type=Path)
    s = sub.add_parser("select"); s.set_defaults(go=cmd_select)
    s.add_argument("--system", default="LCR-A", help="LCR-G, LCR-A or an evaluated trained pathway")
    s.add_argument("--n", type=int, default=8, help="images printed per outcome")
    s.add_argument("--export", type=int, default=0, help="also write this many image files, taking outcomes in turn")
    s.add_argument("--ids", nargs="+", help="write exactly these half-B images instead")
    s = sub.add_parser("verify"); s.set_defaults(go=cmd_verify)
    s.add_argument("--n", type=int, default=4)
    s.add_argument("--score-tol", type=float, default=0.1, help="largest accepted drift of a logit or log-probability")
    s.add_argument("--min-iou", type=float, default=0.9)
    s = sub.add_parser("average-image"); s.set_defaults(go=lambda a: print("average image", live.average_image().shape))
    for s in sub.choices.values():
        s.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    keep_out = a.out / ".gitignore"
    if not keep_out.exists():                          # dataset images must never reach the public repository
        keep_out.write_text("*\n")
    a.go(a)


if __name__ == "__main__":
    main()
