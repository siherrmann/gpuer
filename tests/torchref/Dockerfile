# PyTorch reference image of tests/torchref: CPU torch, numpy and the transformers modules the RoPE references import.
# torchref.go starts it once per test binary, mounts the run folders at /work and runs each script with python3.
FROM python:3.15-slim@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /tmp/requirements.txt
RUN useradd --create-home ref
USER ref
CMD ["sleep", "infinity"]
