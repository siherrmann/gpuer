# torchref: PyTorch reference tests

Compare gpuer / modelrunner kernels and models against an independent PyTorch implementation. Python scripts here are
run in a Docker container (`Dockerfile`, CPU torch, started once per test binary). There is no host-Python path (removed in W36); tests
skip cleanly (with the reason) when no Docker daemon is reachable.

## Running

```
cd gpuer && go test -timeout 300s ./tests/shaders -run Torch        # kernel tests (numpy + torch)
cd modelrunner && go test -timeout 900s -run 'TestTorch|TestGold' ./modalities/extract   # GLiNER/GLiREL
```

The GLiNER/GLiREL tests additionally need `gliner glirel transformers safetensors sentencepiece` in the image (`requirements-extract.txt`,
exact versions; `requirements-extract.lock.txt` is the full freeze) and skip otherwise (`Env.RequireModules`).

## GLiNER / GLiREL reference (`extract_ref.py`, `extract_cfg/`)

* Uses the real `gliner` and `glirel` packages with the **local checkpoints** (`modelrunner/.cache/grapher-models`, in the
  container bind-mounted read-only at `/models`). Nothing is downloaded.
* The packages cannot read those checkpoints directly (safetensors + deberta `config.json` + `spm.model`, no hub layout and a
  Flair-era token layout with 128004 embedding rows), so `extract_ref.py` builds the backbone from the local config and the
  tokenizer from `spm.model`, and pre-adds the marker tokens at ids 128002/128003 (see its docstring). `extract_cfg/` holds
  the upstream training configs (`glirel-large-v0`, `gliner_small-v2.1`; `label_embed_strategy` = `both`) and `labelsets.json`.
* Standalone dump: `python extract_ref.py gen ATOMS.json OUT.json [LIMIT]` (entities + relation scores for strategy `both`
  and `ent_token`), `python extract_ref.py gensets ATOMS.json OUT.json` (several relation label sets).
* Fixtures: `modelrunner/modalities/extract/testdata/w26_gold50.json` (50 atoms, <1 MB) is such a dump; the golden test
  `TestGoldExtract` needs no Python at all. Regenerate with `gen` on `testdata/w26_gold50_atoms.json`.
* Tests: `modelrunner/modalities/extract/torch_extract_test.go` (the packed MathEngine ops: BiLSTM, disentangled attention, GemmBiasAct,
  MLP, span hidden; live end-to-end vs Python; each on the cpu platform and on ROCm when present), `gold_extract_test.go` (fixture, Run and
  ExtractMany) and `parity250_test.go` (250 atoms vs the Python dump and the W26 Go results, throughput).

## The image

`requirements.in` names the direct packages, `requirements.txt` is the resolved list with the hash of every file and the
only thing the `Dockerfile` installs (`--require-hashes`); the base image is pinned by digest. After a change of
`requirements.in` regenerate the list with the command in the first lines of `requirements.txt`, run in a
`python:3.13-slim` container with `uv`. `requirements-extract.txt` and its lock are not part of the image; `osv-scanner.toml`
says why their known vulnerabilities are accepted.

## Protocol

`protocol.py`: tensors cross as little-endian float32 `.bin` files plus a JSON manifest (`in.json` / `out.json`).

## Container status (W26, updated W36)

The shipped `Dockerfile` installs only numpy + torch (CPU). In container mode therefore everything that needs `transformers` or
`gliner`/`glirel` (`TestTorchDisentangledAttention`, `TestTorchExtractEndToEnd`) skips with the missing-module reason; the checkpoint
directory is bind-mounted at `/models` for when the image is extended with `requirements-extract.txt`
(`RUN pip install -r requirements-extract.txt`). That image extension and the container path were **not run** in W26; all
extract tests were run with a host interpreter (since removed in W36). `TestGoldExtract` needs neither Python nor Docker.

The W26 host venv (`.cache/w26/venv`) was deleted in W31 (no host Python wanted); the container image (Dockerfile) installs the whole stack, so `TestTorch*` of the extract package run in the container or skip with the missing-module reason. `protocol.py` reads/writes the manifests as UTF-8 (the Windows default cp1252 corrupted non-ASCII text parameters such as em dashes, which shifted word indices).

## W34: container mode on Windows, gliner-x-base reference

* The container bind mounts are `mount.Mount` entries (a `C:\path:/target` string in `HostConfig.Binds` is rejected on Windows hosts: "invalid bind mount"). Since W36 there is no host-interpreter fallback at all: reference tests run only in the container and skip with the Docker error when no daemon is reachable.
* `xbase_ref.py`: reference for `knowledgator/gliner-x-base` (real `gliner` package, local checkpoint `grapher-models/gliner-x-base`, `words_splitter_type` forced to
  `whitespace` in a copy of the config). Used by `modelrunner/modalities/extract/xbase_test.go` (`TestTorchXBaseParity`: token ids, encoder output, span probabilities, entities;
  `TestTorchRelBiasAttention`: the T5 attention op against `transformers.T5Attention`; `TestTorchT5Bucket`).
