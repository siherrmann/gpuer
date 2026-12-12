# PyTorch reference image of tests/torchref: CPU torch, numpy and the transformers modules the RoPE references import.
# torchref.go starts it once per test binary, mounts the run folders at /work and runs each script with python3.
FROM python:3.11-slim
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu \
 && pip install --no-cache-dir numpy==2.1.3 transformers==4.57.1 tokenizers==0.22.2 huggingface_hub==0.36.2 safetensors==0.8.0
RUN useradd --create-home ref
USER ref
CMD ["sleep", "infinity"]
