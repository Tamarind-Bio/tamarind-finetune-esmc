# ESMC finetuning image. PUBLIC base only; every weight and dependency is fetched at build time (the runtime has no
# network) from a public URL at a pinned revision. Nothing is built or pushed from this repo: the platform builds it.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# Python 3.12, as the built-in ESMC image. uv provisions it (public python-build-standalone) into a venv. uv installs the interpreter
# under the build user's home (/root/.local/share/uv/python) by default and the venv's bin/python is a symlink into it; the platform runs
# the tool as uid 1000, which cannot traverse /root, so `python` was "command not found" (staging job log, exit 127). Install the
# interpreter outside /root and make it world-readable.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
RUN pip install --no-cache-dir uv==0.10.8 && uv venv --python 3.12 /opt/venv && chmod -R a+rX /opt/uv-python /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:${PATH}
# The built-in image forces GNU threading: an MKL-linked numpy plus a libgomp-linked dependency abort under INTEL.
ENV MKL_THREADING_LAYER=GNU

# torch 2.6.0 cu124 (the built-in image's pin; the cu124 index has nothing newer for cp312).
RUN uv pip install --no-cache torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# Numerical stack, peft (LoRA) and datasets/sklearn, pinned to what the built-in image resolved.
RUN uv pip install --no-cache \
      "numpy<2" scipy einops safetensors huggingface_hub tokenizers accelerate peft==0.19.1 \
      "datasets<3" pyarrow==18.1.0 scikit-learn pandas==3.0.3

# flash-attn after torch, no build isolation so it sees the pinned torch (fetches the prebuilt cu12/torch2.6 wheel).
# STAYS AT 2.7.4.post1, as in the built-in image.
RUN uv pip install --no-cache packaging ninja \
    && uv pip install --no-cache flash-attn==2.7.4.post1 --no-build-isolation

# The SDK from a pinned commit of the public repo: PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter.
# (A tarball URL, not git+https.)
RUN printf 'torch==2.6.0\nnumpy<2\n' > /tmp/constraints.txt \
    && uv pip install --no-cache --constraint /tmp/constraints.txt \
      https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz

# The transformers build that ships models/esmc: commit ef32577f55da19a4989cd7b22e004dc43a4998cb (4.57.6), the SHA the
# built-in image pins. The built-in image installs it from github.com/Biohub/transformers, which now returns 404;
# the same commit is served from the public evolutionaryscale/transformers repository (a fork of
# huggingface/transformers, Apache-2.0), so the tarball URL below resolves to the identical tree.
RUN uv pip install --no-cache --constraint /tmp/constraints.txt \
      https://github.com/evolutionaryscale/transformers/archive/ef32577f55da19a4989cd7b22e004dc43a4998cb.tar.gz

# PEFT calls the classification models with inputs_embeds=None; add the parameter (see the script).
COPY docker/patch_esmc_inputs_embeds.py /tmp/patch_esmc_inputs_embeds.py
RUN python /tmp/patch_esmc_inputs_embeds.py && rm /tmp/patch_esmc_inputs_embeds.py

# ESMC 300M / 600M weights: the public .pth files at pinned Hugging Face revisions (sha256-checked), converted ONCE here
# to Hugging Face safetensors under /opt/esmc/hf (the built-in tool converted on first use at run time). Outside /app.
ENV ESMC_HF_CACHE=/opt/esmc/hf
COPY docker/convert_esmc.py /opt/esmc/convert_esmc.py
RUN set -eux; mkdir -p /opt/esmc/hf /tmp/pth; \
    curl -fL --retry 5 -o /tmp/pth/300m.pth \
      https://huggingface.co/biohub/esmc-300m-2024-12/resolve/7f10b20ae75017b2dbc884070e03434515709a8d/data/weights/esmc_300m_2024_12_v0.pth; \
    echo "323dff9fbf3fef297a74f4f18b6528e6f2e599b0bcf72b6927516804015becea  /tmp/pth/300m.pth" | sha256sum -c -; \
    python /opt/esmc/convert_esmc.py --pth /tmp/pth/300m.pth --size 300m --out /opt/esmc/hf/300m-mlm --model-cls mlm; \
    rm -f /tmp/pth/300m.pth
RUN set -eux; \
    curl -fL --retry 5 -o /tmp/pth/600m.pth \
      https://huggingface.co/biohub/esmc-600m-2024-12/resolve/e4d83bc7e10fd55c92e598e545f4a76bf04a6e5c/data/weights/esmc_600m_2024_12_v0.pth; \
    echo "8ef856e1a237ee3f995442df997a962e70057faadecf38fc0c8561bd3c2f4324  /tmp/pth/600m.pth" | sha256sum -c -; \
    python /opt/esmc/convert_esmc.py --pth /tmp/pth/600m.pth --size 600m --out /opt/esmc/hf/600m-mlm --model-cls mlm; \
    rm -rf /tmp/pth

# Build-time gate (no GPU needed): the model code imports, the tokenizer builds from config.json alone, both converted
# checkpoints are present.
RUN python -c "\
import os, inspect, torch, numpy; \
import transformers.models.esmc.modeling_esmc as m; \
from transformers import AutoTokenizer; \
assert torch.__version__.startswith('2.6.0'), torch.__version__; \
assert numpy.__version__.startswith('1.'), numpy.__version__; \
assert 'inputs_embeds' in inspect.signature(m.ESMCForSequenceClassification.forward).parameters; \
[AutoTokenizer.from_pretrained('/opt/esmc/hf/%s-mlm' % s) for s in ('300m', '600m')]; \
assert all(os.path.getsize('/opt/esmc/hf/%s-mlm/model.safetensors' % s) > 500_000_000 for s in ('300m', '600m')); \
print('esmc image gate OK')"

# Nothing is fetched from the Hub at run time.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

WORKDIR /app
COPY . /app
