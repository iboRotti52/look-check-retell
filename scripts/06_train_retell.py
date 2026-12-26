"""Train the gated Retell pathway (or one of its matched controls) and evaluate on validation.

    python scripts/06_train_retell.py --mode ours   --rho 0.15
    python scripts/06_train_retell.py --mode b0plus            # no-evidence control
    python scripts/06_train_retell.py --mode b3     --rho 0.15 # detector-selected regions
    python scripts/06_train_retell.py --mode b2                # image-level tags

All modes share the frozen captioner (decoder fine-tuned on --decoder), the
training images (the other half), the pathway architecture, the optimiser and
the number of updates. Only the evidence differs.
"""
import argparse
import math
import json
import time

import numpy as np
import torch

import _common  # noqa: F401
from lcr import cache, check, claims, config, data, evidence, metrics, pipeline, retell, record_migration
from lcr.captioner import Captioner
from lcr.vocab import CLASSES, KIND


class Bank:
    """Cached per-image inputs for one split."""

    def __init__(self, rows, queries=None):
        self.rows = {r["id"]: r for r in rows}
        self.q = pipeline.class_queries() if queries is None else queries
        self.blip, self.owl = {}, {}

    def _open(self, sp):
        if sp not in self.blip:
            self.blip[sp], self.owl[sp] = cache.open_blip(sp), cache.OwlCache(sp)

    def embeds(self, ids, dev):
        out = []
        for iid in ids:
            sp, idx = data.parse_id(iid); self._open(sp)
            out.append(np.asarray(self.blip[sp][idx]))
        return torch.from_numpy(np.stack(out)).float().to(dev)

    def prop_scores(self, iid):
        sp, idx = data.parse_id(iid); self._open(sp)
        prop = self.owl[sp][idx]
        return prop, check.score(prop, self.q)


def evaluate(cap, pathway, bank, ids, mode, th, refs, condition="real", seed=0, bs=32):
    """Generate on `ids` under an evidence condition: real / masked / false / reverse."""
    rng = np.random.default_rng(seed)
    gens, used = {}, {}
    for s in range(0, len(ids), bs):
        chunk = ids[s:s + bs]
        feats = []
        for iid in chunk:
            prop, scores = bank.prop_scores(iid)
            row = bank.rows[iid]
            if condition == "masked" or mode == "b0plus":
                f, recs = [], []
            elif condition == "false" and mode in ("ours", "b3"):
                recs = evidence.records_for(row, mode, th)
                present = claims.reference_classes(refs[iid])
                best = scores.max(axis=0) if len(scores) else np.zeros(len(CLASSES))
                absent = [c for j, c in enumerate(CLASSES)
                          if c not in present and best[j] < 0.05 and KIND[c] == "thing"]
                recs = evidence.false_evidence(recs, absent, rng)
                f, _ = evidence.features(row, mode, th, prop, scores, override=recs)
            elif condition == "reverse" and mode in ("ours", "b3"):
                recs = evidence.reverse_evidence(evidence.records_for(row, mode, th))
                f, _ = evidence.features(row, mode, th, prop, scores, override=recs)
            else:
                recs = evidence.records_for(row, mode, th) if mode in ("ours", "b3") else []
                f, _ = evidence.features(row, mode, th, prop, scores)
            feats.append(f); used[iid] = recs
        pathway.set_evidence(retell.collate(feats).to(cap.dev))
        for iid, text in zip(chunk, cap.decode(cap.generate(bank.embeds(chunk, cap.dev)))):
            gens[iid] = text
    return gens, used


def behaviour(gens, used, bank, refs):
    """Automatic (NOT human-verified) descriptions of what the outputs did to draft claims."""
    n_img = len(gens)
    changed = sum(gens[i] != bank.rows[i]["draft"] for i in gens)
    stat = dict(contra=0, contra_kept=0, contra_alt=0, supp=0, supp_kept=0,
                unsup_ref=0, unsup_ref_kept=0, sup_ref=0, sup_ref_kept=0)
    for iid, text in gens.items():
        out_cls = {c.cls for c in claims.extract(text)}
        recs = used.get(iid) or []
        for j, c in enumerate(bank.rows[iid]["claims"]):
            kept = c["cls"] in out_cls
            key = "sup_ref" if c["in_refs"] else "unsup_ref"
            stat[key] += 1; stat[key + "_kept"] += kept
            if j < len(recs):
                r = recs[j]
                if r["verdict"] == "contradicted":
                    stat["contra"] += 1; stat["contra_kept"] += kept
                    stat["contra_alt"] += r["alt"] in out_cls
                elif r["verdict"] == "supported":
                    stat["supp"] += 1; stat["supp_kept"] += kept
    pct = lambda a, b: 100 * a / b if b else float("nan")
    return dict(
        changed_captions=pct(changed, n_img),
        n_contradicted=stat["contra"],
        contradicted_claim_retained=pct(stat["contra_kept"], stat["contra"]),
        alternative_adopted=pct(stat["contra_alt"], stat["contra"]),
        supported_claim_retained=pct(stat["supp_kept"], stat["supp"]),
        ref_supported_retained=pct(stat["sup_ref_kept"], stat["sup_ref"]),
        ref_unsupported_retained=pct(stat["unsup_ref_kept"], stat["unsup_ref"]),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=evidence.MODES)
    ap.add_argument("--decoder", default="A")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rho", type=float, default=0.15)
    ap.add_argument("--p-drop", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--attn", default="lcr", help="lcr (main) or an explicit historical pipeline suffix")
    ap.add_argument("--report-validation", action="store_true",
                    help="after fixed-epoch training only, explicitly report on prepared validation records")
    ap.add_argument("--img-drop", type=float, default=0.0,
                    help="training only: probability that an example sees only a random subset of image patches")
    ap.add_argument("--img-keep", type=float, default=0.1, help="fraction of patches kept when --img-drop fires")
    ap.add_argument("--cem", type=float, default=0.0, help="weight of the counterfactual evidence margin (0 = off)")
    ap.add_argument("--cem-margin", type=float, default=1.0, help="required drop in nats for fully trusted evidence")
    ap.add_argument("--cem-no-trust", action="store_true", help="ablation: kappa = 1 for every record")
    ap.add_argument("--cem-withdraw-only", action="store_true", help="ablation: no misleading substitutes")
    ap.add_argument("--cem-target", type=float, default=0.0,
                    help="CEM+: weight of CE(withdrawn evidence, the same reference with that phrase cut out)")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--no-epoch-eval", action="store_true",
                    help="skip the per-epoch B_cal generation: a diagnostic only, it never selects anything")
    ap.add_argument("--preflight", action="store_true",
                    help="validate the current S4 input artifacts and B membership without loading BLIP or training")
    a = ap.parse_args()
    current = a.attn == "lcr"
    if a.attn == "lcr4":
        ap.error("Use --attn lcr for the current S4 path, including verification")
    if current and a.decoder != "A":
        ap.error("The unified bundle is calibrated for decoder A")
    if current and a.mode not in ("ours", "b0plus"):
        ap.error("S4 development currently supports ours and b0plus; matched detector/tag controls need separate verification")
    if a.preflight and not current:
        ap.error("Preflight is for the current S4 path")
    if a.epochs < 1 or a.bs < 1 or a.limit < 0:
        ap.error("epochs and bs must be positive, and limit nonnegative")
    other = "B" if a.decoder == "A" else "A"
    sfx = f"_{pipeline.lcr_tag()}" if current else ("" if a.attn == "raw" else f"_{a.attn}")
    name = a.mode + (f"_{a.tag}" if a.tag else "") + sfx

    from lcr.region_evidence import partition
    record_path = config.CACHE / "pipeline" / f"{a.decoder}_{other}{sfx}.json"
    checker = None
    record_sha = None
    if current:
        from lcr.region_evidence import RegionChecker
        from lcr.retell_preflight import split_verified_rows
        if sfx != "_lcr4":
            raise ValueError("Current Retell development expects S4")
        required = [record_path, config.RESULTS / "lcr4_contract.json",
                    config.CACHE / "ckpt" / "decoder_A.pt", cache.blip_path("train"),
                    cache.owl_path("train"), config.RESULTS / "confusion_table.json"]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing automatic inputs (not human labels): " + ", ".join(missing))
        checker = RegionChecker.load()
        record_sha = record_migration.file_sha256(record_path)
        report = cache.load_json(config.RESULTS / "lcr4_contract.json")
        if not record_migration.verified_s4(report, record_sha, checker.bundle["id"]):
            raise ValueError("Use the verified migrated S4 artifact and run scripts/39_verify_lcr.py --mode check4")
        rows = cache.load_json(record_path)
        if record_migration.file_sha256(record_path) != record_sha:
            raise ValueError("S4 records changed while loading")
        fit_rows, cal_rows = split_verified_rows(rows, data.ids("B"), checker.bundle["id"], partition)
        if a.preflight:
            print(json.dumps(dict(bundle_id=checker.bundle["id"], records_sha256=record_sha,
                                  fit=len(fit_rows), cal=len(cal_rows),
                                  note="B_cal is development only; no human labels needed"), indent=2))
            return
        train, val = Bank(fit_rows, checker.queries), Bank(cal_rows, checker.queries)
    else:
        rows = cache.load_json(record_path)
        train = Bank([r for r in rows if partition(r["id"]) == "fit"])
        val = Bank([r for r in rows if partition(r["id"]) == "cal"])

    if a.cem and a.mode != "ours":
        ap.error("--cem needs claim evidence (--mode ours)")
    if a.cem_target and not a.cem:
        ap.error("--cem-target extends --cem")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    order_rng = np.random.default_rng(a.seed)
    cf_rng = np.random.default_rng(a.seed + 1)      # own stream: --cem must not change the corruption draws
    th = pipeline.thresholds()
    cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / f"decoder_{a.decoder}.pt"))
    pathway = retell.RetellPathway(cap.model).to(cap.dev).install(cap.model.text_decoder)

    train_ids = list(train.rows)[: a.limit or None]
    val_ids = list(val.rows)[: a.limit or None]
    refs = {i: data.references(i) for i in train_ids}
    val_refs = {i: data.references(i) for i in val_ids}
    present = {i: claims.reference_classes(refs[i]) for i in train_ids}
    table = cache.load_json(config.RESULTS / "confusion_table.json")
    pairs = [(i, k) for i in train_ids for k in range(5)]

    opt = torch.optim.AdamW(retell.optimiser_groups(pathway), lr=a.lr)
    total = a.epochs * math.ceil(len(pairs) / a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.1)
    log = dict(args=vars(a), thresholds=th, trainable_params=pathway.num_trainable(),
               selection="fixed final epoch; B_cal diagnostics; no validation epoch selection",
               bundle_id=checker.bundle["id"] if current else None,
               records_sha256=record_sha, n_cal_images=len(val_ids),
               n_train_images=len(train_ids), loss_curve=[], gate_curve=[], epochs=[],
               evidence_stats=dict(tokens=0, corrupted=0, verdicts={}))
    # sanity: before any update the system must reproduce the frozen captioner
    pathway.eval()
    g0, _ = evaluate(cap, pathway, val, val_ids[:16], a.mode, th, val_refs)
    log["init_identical_to_draft"] = all(g0[i] == val.rows[i]["draft"] for i in g0)
    print("init identical to drafts:", log["init_identical_to_draft"], flush=True)
    if current and not log["init_identical_to_draft"]:
        raise ValueError("Frozen captioner does not reproduce the sampled S4 drafts; resolve provenance before training")

    step, t0 = 0, time.time()
    ckpt = config.CACHE / "ckpt" / f"retell_{name}_{a.decoder}.pt"
    if ckpt.exists() or (config.RESULTS / f"retell_{name}.json").exists():
        raise FileExistsError("Retell output exists; use a distinct --tag to keep this experiment separate")
    for ep in range(a.epochs):
        pathway.train()
        order = order_rng.permutation(len(pairs)); run, cem_run, cut_run = [], [], []
        for s in range(0, len(order), a.bs):
            batch = [pairs[j] for j in order[s:s + a.bs]]
            feats, cf = [], []
            for b, (iid, k) in enumerate(batch):
                prop, scores = train.prop_scores(iid)
                f, info = evidence.features(train.rows[iid], a.mode, th, prop, scores, rng=rng, rho=a.rho,
                                            p_drop=a.p_drop, table=table, present=present[iid])
                feats.append(f)
                if a.cem:
                    hit = evidence.counterfactual(info["recs"], info["true"],
                                                  {c.cls for c in claims.extract(refs[iid][k])}, present[iid], cf_rng,
                                                  kinds=("withdraw",) if a.cem_withdraw_only else ("withdraw", "mislead"),
                                                  trust=not a.cem_no_trust)
                    if hit:
                        cf.append((b, evidence.features(train.rows[iid], a.mode, th, prop, scores, override=hit[0])[0],
                                   hit[1], hit[2], evidence.withdrawn_target(refs[iid][k], hit[0], hit[1]) if a.cem_target else None))
                es = log["evidence_stats"]
                es["tokens"] += info["n"]; es["corrupted"] += info["corrupted"]
                for v in info["verdicts"]:
                    es["verdicts"][v] = es["verdicts"].get(v, 0) + 1
            pathway.set_evidence(retell.collate(feats).to(cap.dev))
            ids, mask = cap.encode_captions([refs[i][k] for i, k in batch])
            emb = train.embeds([i for i, _ in batch], cap.dev)
            img_mask = None
            if a.img_drop > 0:
                # patch dropout: the decoder must recover the objects from the evidence when the image is degraded
                img_mask = torch.ones(emb.shape[:2], dtype=torch.long, device=cap.dev)
                hit = torch.rand(emb.shape[0], device=cap.dev) < a.img_drop
                drop = torch.rand(emb.shape[0], emb.shape[1] - 1, device=cap.dev) >= a.img_keep
                img_mask[:, 1:] = torch.where(hit[:, None] & drop, 0, 1)
            ids, mask = ids.to(cap.dev), mask.to(cap.dev)
            out = cap.decoder_forward(ids, mask, emb, labels=True, img_mask=img_mask)
            loss = out.loss
            pos = {}
            for b, _, cls, *_ in cf:
                ws, at = cap.word_alignment(ids[b])
                pos[b] = next((at[c.index] for c in claims.extract_from_words(ws) if c.cls == cls), None)
            cf = [x for x in cf if pos[x[0]] is not None]      # truncated captions can lose the word
            if cf:
                rows_cf = torch.tensor([x[0] for x in cf], device=cap.dev)
                pathway.set_evidence(retell.collate([x[1] for x in cf]).to(cap.dev))
                cf_out = cap.decoder_forward(ids[rows_cf], mask[rows_cf], emb[rows_cf],
                                             img_mask=None if img_mask is None else img_mask[rows_cf])
                cem, gap = retell.margin_loss(out.logits[rows_cf], cf_out.logits, ids[rows_cf],
                                              [pos[x[0]] for x in cf], [x[3] for x in cf], a.cem_margin)
                loss = loss + a.cem * cem
                cem_run.append((float(cem), float(gap), len(cf)))
            told = [(b, f, t) for b, f, t in ((x[0], x[1], x[4]) for x in cf) if t] if a.cem_target else []
            if told:
                rows_cut = torch.tensor([b for b, _, _ in told], device=cap.dev)
                pathway.set_evidence(retell.collate([f for _, f, _ in told]).to(cap.dev))
                cut_ids, cut_mask = cap.encode_captions([t for *_, t in told])
                cut = cap.decoder_forward(cut_ids.to(cap.dev), cut_mask.to(cap.dev), emb[rows_cut], labels=True,
                                          img_mask=None if img_mask is None else img_mask[rows_cut]).loss
                loss = loss + a.cem_target * cut
                cut_run.append((float(cut), len(told)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pathway.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            run.append(out.loss.item())
            if step % 25 == 0:
                log["loss_curve"].append([step, float(np.mean(run[-25:]))])
                log["gate_curve"].append([step, pathway.gates()])
            if step % 100 == 0:
                print(f"ep {ep} step {step}/{total} loss {np.mean(run[-100:]):.3f} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
        pathway.eval()
        sc = {}
        if not a.no_epoch_eval:
            gens, used = evaluate(cap, pathway, val, val_ids, a.mode, th, val_refs)
            sc = {**metrics.caption_scores(gens, val_refs), **metrics.ruor(gens, val_refs)}
        if cem_run:
            sc["cem_loss"], sc["cem_gap_nats"], sc["cem_per_batch"] = (float(x) for x in np.mean(cem_run, axis=0))
        if cut_run:
            sc["cut_ce"], sc["cut_per_batch"] = (float(x) for x in np.mean(cut_run, axis=0))
        log["epochs"].append(dict(epoch=ep + 1, train_loss=float(np.mean(run)), **sc))
        print("epoch", ep + 1, log["epochs"][-1], flush=True)
        # Fixed schedule: validation is never an epoch selector.
        torch.save(pathway.state_dict(), ckpt)
        log["final_epoch"] = ep + 1
        log["minutes"] = (time.time() - t0) / 60

    # ---- final B_cal diagnostic, or explicit one-time validation reporting after training
    retell.load_pathway_state(pathway, torch.load(ckpt, map_location=cap.dev)); pathway.eval()
    if a.report_validation:
        val = Bank(cache.load_json(config.CACHE / "pipeline" / f"{a.decoder}_validation{sfx}.json"),
                   checker.queries if current else None)
        if a.attn == "lcr" and any(r.get("bundle_id") != checker.bundle["id"] for r in val.rows.values()):
            raise ValueError("Validation records do not match the training bundle")
        val_ids = list(val.rows)[: a.limit or None]
        val_refs = {i: data.references(i) for i in val_ids}
    log["report_split"] = "validation" if a.report_validation else "B_cal (development, not independent)"
    log["gates"] = pathway.gates()
    draft = {i: val.rows[i]["draft"] for i in val_ids}
    log["draft"] = {**metrics.caption_scores(draft, val_refs), **metrics.ruor(draft, val_refs)}
    log["conditions"], outputs = {}, {}
    conds = ["real", "masked"] + (["false", "reverse"] if a.mode in ("ours", "b3") else [])
    real_used = None
    for cond in conds:
        gens, used = evaluate(cap, pathway, val, val_ids, a.mode, th, val_refs, condition=cond)
        if cond == "real":
            real_used = used
        # behaviour is always traced against the REAL records so that conditions are comparable
        beh = behaviour(gens, real_used, val, val_refs)
        log["conditions"][cond] = {**metrics.caption_scores(gens, val_refs), **metrics.ruor(gens, val_refs), **beh}
        outputs[cond] = gens
        print(cond, log["conditions"][cond], flush=True)
    # evidence sensitivity: share of captions that change when only the evidence changes
    log["sensitivity"] = {c: 100 * float(np.mean([outputs[c][i] != outputs["real"][i] for i in val_ids]))
                          for c in conds if c != "real"}
    print("sensitivity", log["sensitivity"], flush=True)
    cache.save_json(log, config.RESULTS / f"retell_{name}.json")
    suffix = "validation" if a.report_validation else "B_cal"
    cache.save_json(dict(draft=draft, **outputs), config.CACHE / "pipeline" / f"retell_{name}_{suffix}_outputs.json")
    cache.save_json(dict(bundle_id=log["bundle_id"], records_sha256=record_sha,
                         args=vars(a), report_split=log["report_split"],
                         evidence_schema="per-region scores, pooled claim verdict, no image maximum",
                         final_epoch=a.epochs), ckpt.with_suffix(".json"))


if __name__ == "__main__":
    main()
