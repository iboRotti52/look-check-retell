"""BLIP-ITM ("does this sentence belong to this picture?") over tmp/jobs.json; stops after LIMIT seconds and resumes. MPS, under the shared model lock. -> tmp/itm.json {picture: {caption: logit}}"""
import collections, json, os, sys, time
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2])]
from lcr import coco, config, data
from transformers import BlipForImageTextRetrieval, BlipProcessor


@torch.no_grad()
def main(limit, only=None):
    t0 = time.time(); coco.register(); G = json.load(open(HERE / "tmp/jobs.json")); F = HERE / "tmp/itm.json"; out = json.load(open(F)) if F.exists() else {}
    by = collections.OrderedDict()
    for g in G:
        for i, t in g:
            if t not in out.get(i, {}): by.setdefault(i, dict.fromkeys([])); by[i][t] = None
    todo = list(by)[:only]; name = "Salesforce/blip-itm-base-coco"; P = BlipProcessor.from_pretrained(name, local_files_only=True); M = BlipForImageTextRetrieval.from_pretrained(name, local_files_only=True).to(config.device()).eval(); print(len(by), "pictures to do, loaded", round(time.time() - t0), "s", flush=True)
    for b in range(0, len(todo), 8):
        if time.time() - t0 > limit: break
        I = todo[b:b + 8]; v = M.vision_model(pixel_values=P(images=[data.load_image(i) for i in I], return_tensors="pt")["pixel_values"].to(M.device))[0]; T = [(n, t) for n, i in enumerate(I) for t in by[i]]
        for c in range(0, len(T), 64):
            q = T[c:c + 64]; e = P.tokenizer([t for _, t in q], return_tensors="pt", padding=True).to(M.device); w = v[[n for n, _ in q]]; h = M.text_encoder(input_ids=e["input_ids"], attention_mask=e["attention_mask"], encoder_hidden_states=w, encoder_attention_mask=torch.ones(w.shape[:2], dtype=torch.long, device=M.device)).last_hidden_state[:, 0]; z = M.itm_head(h); z = (z[:, 1] - z[:, 0]).float().cpu().tolist()
            for (n, t), x in zip(q, z): out.setdefault(I[n], {})[t] = x
    json.dump(out, open(F, "w")); print(len(out), "pictures read,", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__": main(float(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else None)
