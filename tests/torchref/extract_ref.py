"""PyTorch reference for modelrunner/modalities/extract (GLiNER-small-v2.1 + GLiREL).

Uses the real `gliner` and `glirel` packages with the LOCAL checkpoints in
modelrunner/.cache/grapher-models, bind-mounted read-only at /models in the
container (no weights are downloaded). The upstream packages cannot read those
checkpoints directly, so this module adapts them:

* the checkpoints are safetensors with a deberta-v2 `config.json` and an
  `spm.model` (no HF hub layout) -> the backbone is built from that config
  and the tokenizer from spm.model;
* both checkpoints use the old Flair-era token layout
  ([FLERT]=128001, marker1=128002, marker2=128003, 128004 embedding rows).
  gliner reproduces it natively (<<ENT>>=128002, <<SEP>>=128003). glirel 1.x
  would add [REL],[E],[/E] and [SEP] (existing id 2) -> 128005 rows, a size
  mismatch with the checkpoint; so [REL]=128002 and a separate separator word
  ([SEPMARK]=128003) are pre-added and further add_tokens are made no-ops;
* extract_cfg/*.json are the upstream training configs (glirel-large-v0 /
  gliner_small-v2.1); label_embed_strategy "both" is that config's value.

Standalone:  python extract_ref.py gen ATOMS.json OUT.json [LIMIT]
"""
import json
import os
import re
import shutil
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
CFGDIR = os.path.join(HERE, "extract_cfg")
# MODELS is where the container mounts the checkpoints (torchref.go).
MODELS = "/models"

ENT_LABELS = ["person", "organization", "location", "date", "event", "product", "concept"]
REL_LABELS = ["located in", "part of", "founded by", "works for", "member of", "capital of", "created by", "author of"]


# ---------------------------------------------------------------- GLiNER
def load_gliner(work):
    from gliner import GLiNER
    G = MODELS
    d = os.path.join(work, "gliner_local")
    tok = os.path.join(work, "deberta_tok")
    os.makedirs(d, exist_ok=True)
    os.makedirs(tok, exist_ok=True)
    for f in ("config.json", "spm.model", "tokenizer_config.json"):
        shutil.copy(os.path.join(G, "deberta-v3-small", f), os.path.join(tok, f))
    cfg = json.load(open(os.path.join(CFGDIR, "gliner_config.json")))
    cfg["model_name"] = tok
    json.dump(cfg, open(os.path.join(d, "gliner_config.json"), "w"))
    dst = os.path.join(d, "model.safetensors")
    if not os.path.exists(dst):
        src = os.path.join(G, "gliner-small-v2.1", "model.safetensors")
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy(src, dst)
    m = GLiNER.from_pretrained(d, local_files_only=True, load_tokenizer=True)
    m.eval()
    return m


# ---------------------------------------------------------------- GLiREL
class _Tok:
    def __init__(self, t):
        self._t = t

    def __getattr__(self, n):
        return getattr(self._t, n)

    def __len__(self):
        return len(self._t)

    def __call__(self, *a, **k):
        return self._t(*a, **k)

    def add_tokens(self, *a, **k):
        return 0

    def add_special_tokens(self, *a, **k):
        return 0


def load_glirel(strategy=None):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, DebertaV2TokenizerFast
    import glirel.modules.transformer_embeddings as te
    G = MODELS

    def patched(self, model_name, fine_tune, subtoken_pooling, allow_long_sentences=True):
        torch.nn.Module.__init__(self)
        self.name = "TransformerWordEmbeddings(%s)" % model_name
        self.model_name = model_name
        self.fine_tune = fine_tune
        self.subtoken_pooling = subtoken_pooling
        self.allow_long_sentences = allow_long_sentences
        t = DebertaV2TokenizerFast(os.path.join(G, "glirel-beta", "spm.model"))
        t.add_special_tokens({"additional_special_tokens": ["[FLERT]"]})  # 128001
        t.add_tokens(["[REL]", "[SEPMARK]"])                              # 128002, 128003
        self.tokenizer = _Tok(t)
        cfg = AutoConfig.from_pretrained(os.path.join(G, "glirel-beta"))
        self.model = AutoModel.from_config(cfg)
        self._embedding_length = cfg.hidden_size

    te.TransformerWordEmbeddings.__init__ = patched
    from glirel.model import GLiREL as M
    cfg = types.SimpleNamespace(**json.load(open(os.path.join(CFGDIR, "glirel_config.json"))))
    cfg.device = "cpu"
    if strategy:
        cfg.label_embed_strategy = strategy
    m = M(cfg)
    m.sep_token = "[SEPMARK]"
    sd = load_file(os.path.join(G, "glirel-beta", "model.safetensors"))
    r = m.load_state_dict(sd, strict=False)
    assert not r.unexpected_keys and not r.missing_keys, r
    m.eval()
    return m


# ---------------------------------------------------------------- pipeline
WORD_RE = re.compile(r"\w+(?:[-_]\w+)*|\S")


def words_of(text):
    return [(m.group(), m.start(), m.end()) for m in WORD_RE.finditer(text)]


def entities(gl, text, labels, threshold):
    """GLiNER entities as word-index spans (inclusive) + label + score, flat NMS."""
    ws = words_of(text)
    start_to_w = {s: i for i, (_, s, _) in enumerate(ws)}
    end_to_w = {e: i for i, (_, _, e) in enumerate(ws)}
    out = []
    for e in gl.predict_entities(text, labels, flat_ner=True, threshold=threshold):
        out.append({"start": start_to_w[e["start"]], "end": end_to_w[e["end"]], "label": e["label"],
                    "score": float(e["score"]), "text": e["text"]})
    return ws, out


def relations(rl, words, ents, rel_labels, min_score=0.05):
    """All (head,tail,label) with score >= min_score; head/tail are entity indices."""
    if len(ents) < 2:
        return []
    toks = [w for w, _, _ in words]
    ner = [[e["start"], e["end"], e["label"], e["text"]] for e in ents]
    res = rl.predict_relations(toks, rel_labels, threshold=min_score, ner=ner, top_k=-1)
    idx = {(e["start"], e["end"] + 1): i for i, e in enumerate(ents)}
    return [{"head": idx[tuple(r["head_pos"])], "tail": idx[tuple(r["tail_pos"])],
             "label": r["label"], "score": float(r["score"])} for r in res]


def gen(atoms_path, out_path, work, ent_thr=0.3, strategies=("both", "ent_token"), min_score=0.05, limit=0):
    atoms = json.load(open(atoms_path, encoding="utf8"))
    if limit:
        atoms = atoms[:limit]
    gl = load_gliner(work)
    rls = {s: load_glirel(s) for s in strategies}
    res = []
    for i, a in enumerate(atoms):
        ws, ents = entities(gl, a["text"], ENT_LABELS, ent_thr)
        item = {"id": a.get("id", i), "words": [w for w, _, _ in ws], "entities": ents, "relations": {}}
        for s, rl in rls.items():
            item["relations"][s] = relations(rl, ws, ents, REL_LABELS, min_score)
        res.append(item)
        if i % 20 == 0:
            print(i, len(atoms), file=sys.stderr, flush=True)
    with open(out_path, "w", encoding="utf8") as f:
        json.dump({"ent_labels": ENT_LABELS, "rel_labels": REL_LABELS, "ent_threshold": ent_thr,
                   "min_score": min_score, "atoms": res}, f, ensure_ascii=False)


def gen_sets(atoms_path, out_path, work, ent_thr=0.3, min_score=0.3, strategy="both", limit=0):
    """Entities once, relations for every label set in extract_cfg/labelsets.json (strategy 'both')."""
    sets = json.load(open(os.path.join(CFGDIR, "labelsets.json")))
    atoms = json.load(open(atoms_path, encoding="utf8"))
    if limit:
        atoms = atoms[:limit]
    gl = load_gliner(work)
    rl = load_glirel(strategy)
    res = []
    for i, a in enumerate(atoms):
        ws, ents = entities(gl, a["text"], ENT_LABELS, ent_thr)
        item = {"id": a.get("id", i), "words": [w for w, _, _ in ws], "entities": ents, "relations": {}}
        for name, labels in sets.items():
            item["relations"][name] = relations(rl, ws, ents, labels, min_score)
        res.append(item)
        if i % 20 == 0:
            print(i, len(atoms), file=sys.stderr, flush=True)
    with open(out_path, "w", encoding="utf8") as f:
        json.dump({"ent_labels": ENT_LABELS, "label_sets": sets, "ent_threshold": ent_thr, "min_score": min_score,
                   "strategy": strategy, "atoms": res}, f, ensure_ascii=False)


if __name__ == "__main__":
    import tempfile
    if sys.argv[1] == "gensets":
        gen_sets(sys.argv[2], sys.argv[3], tempfile.mkdtemp(prefix="extractref-"))
    elif sys.argv[1] == "gen":
        gen(sys.argv[2], sys.argv[3], tempfile.mkdtemp(prefix="extractref-"),
            limit=int(sys.argv[4]) if len(sys.argv) > 4 else 0)
