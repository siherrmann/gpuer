"""PyTorch reference for the gliner-x family (knowledgator/gliner-x-base, mT5 encoder) used by
modelrunner/modalities/extract (xbase_test.go).

Uses the real `gliner` package with the LOCAL hub-layout checkpoint (modelrunner/.cache/grapher-models/gliner-x-base, bind-mounted
at /models in the container). The only change to the checkpoint is `words_splitter_type`:
"stanza" (the training splitter) is not installed in the image, so the config copy in the work directory says "whitespace"
(gliner's default regex `\\w+(?:[-_]\\w+)*|\\S`, which is what the Go splitter implements; the W30 evaluation did the same).

Per text the reference reports: the prompt token ids, the encoder output (last hidden state after the final RMS norm), the raw
span logits [words, max_width, labels] and the decoded entities of gliner's own predict_entities (flat NER, greedy).
"""
import json
import os
import shutil

import numpy as np

# MODELS is where the container mounts the checkpoints (torchref.go).
MODELS = "/models"


def load_xbase(work, name="gliner-x-base"):
    from gliner import GLiNER
    src = os.path.join(MODELS, name)
    d = os.path.join(work, "xbase_local")
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(src):
        p = os.path.join(src, f)
        if not os.path.isfile(p) or f.endswith((".png", ".onnx")):
            continue
        dst = os.path.join(d, f)
        if os.path.exists(dst):
            continue
        if f.endswith(".safetensors"):
            try:
                os.symlink(p, dst)
            except OSError:
                shutil.copy(p, dst)
        else:
            shutil.copy(p, dst)
    cfgp = os.path.join(d, "gliner_config.json")
    cfg = json.load(open(cfgp, encoding="utf-8"))
    cfg["words_splitter_type"] = "whitespace"
    json.dump(cfg, open(cfgp, "w", encoding="utf-8"))
    m = GLiNER.from_pretrained(d, local_files_only=True, load_tokenizer=True)
    m.eval()
    return m


def words_of(m, text):
    """(word, start_char, end_char) as gliner splits the text."""
    return list(m.data_processor.words_splitter(text))


def run_text(m, text, labels, threshold):
    """Returns dict(ids [T], hidden [T,D], logits [W,MW,L], ents [(w0, w1, label_idx, score)], words)."""
    import torch
    cap = {}
    bl = m.model.token_rep_layer.bert_layer

    def hb(mod, inp, out):
        cap["hidden"] = out[0] if isinstance(out, (tuple, list)) else out

    def hm(mod, args, kwargs, out):
        cap["ids"] = kwargs["input_ids"]
        cap["logits"] = out.logits

    h1 = bl.register_forward_hook(hb)
    h2 = m.model.register_forward_hook(hm, with_kwargs=True)
    try:
        with torch.no_grad():
            ents = m.predict_entities(text, labels, threshold=threshold, flat_ner=True)
    finally:
        h1.remove()
        h2.remove()
    words = words_of(m, text)
    w_of_char = {}
    for wi, (_, s, e) in enumerate(words):
        w_of_char[s] = ("s", wi)
    starts = {s: wi for wi, (_, s, e) in enumerate(words)}
    ends = {e: wi for wi, (_, s, e) in enumerate(words)}
    out_ents = []
    for e in ents:
        out_ents.append([starts[e["start"]], ends[e["end"]], labels.index(e["label"]), e["score"]])
    return {
        "ids": cap["ids"][0].cpu().numpy().astype("f4"),
        "hidden": cap["hidden"][0].cpu().numpy().astype("f4"),
        "logits": cap["logits"][0].cpu().numpy().astype("f4"),
        "ents": np.array(out_ents, dtype="f4").reshape(-1, 4),
        "words": [w for w, _, _ in words],
    }
