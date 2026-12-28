# PyTorch reference image of tests/torchref: CPU torch, numpy and the transformers modules the RoPE references import.
# torchref.go starts it once per test binary, mounts the run folders at /work and runs each script with python3.
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /tmp/requirements.txt
RUN useradd --create-home ref
USER ref
CMD ["sleep", "infinity"]
