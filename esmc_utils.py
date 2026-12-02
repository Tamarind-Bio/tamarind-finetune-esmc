"""ESMC helpers for finetuning and serving: model loading, LoRA wrapping, saving and re-loading a finetuned checkpoint.

Vendored from the built-in esmc tooling: tamarind-utils run_scripts/esmc_utils.py @ 902329d6fde8543587ff656785029af3b68cfbf8
(helpers `resolve_size`, `pick_device`, `pick_dtype`, `normalize_sequence`, `_force_pytorch_backbone`,
`load_esmc_for_finetune`, `wrap_with_lora`, `save_finetuned`, `load_finetuned_for_inference`, `ARCH_FOR_TASK`) and
run_scripts/run_esmc.py (`_log`). The embeddings, scan and ESMFold2 helpers of that file are not part of finetuning
and are not carried over.

What changed from upstream, and why (each is listed under "Differences from the built-in tool" in the README):
  * The ESMC checkpoints are converted from the public `.pth` files to Hugging Face safetensors AT IMAGE BUILD
    (docker/convert_esmc.py), into $ESMC_HF_CACHE (/opt/esmc/hf). Upstream converted on first use at run time and
    wrote a cache under /home/ubuntu; a custom-tool pod has no network and should not rely on a writable cache.
    `ensure_hf_checkpoint` therefore only looks the directory up.
  * The 6B backbone is not offered by the form and its weights are not in the image.
  * The debug-only `_head_bias_str` / `_snapshot_head_state` helpers are not carried over (they only fed a debug print).

Design notes carried over from upstream:
  * `ESMCForMaskedLM` state-dict keys are 1:1 with the public .pth keys after a two-rule rename.
  * Chain-break convention: the UI uses `:` (ESM-2 style), the model wants `|`; `normalize_sequence` maps it.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import time
from typing import Literal

import torch

HF_CACHE_ROOT = pathlib.Path(os.environ.get("ESMC_HF_CACHE", "/opt/esmc/hf"))

# Tamarind captures both stdout and stderr into the customer-visible log. Keep internal save/load diagnostics
# out of it unless explicitly debugging (set ESMC_DEBUG=1).
_DEBUG = os.environ.get("ESMC_DEBUG") == "1"


def _dbg(msg: str) -> None:
    if _DEBUG:
        print(msg, flush=True)


def log(msg: str) -> None:
    """Timestamped progress line, flushed immediately (users watch the run log for liveness)."""
    print(f"[esmc {time.strftime('%H:%M:%S')}] {msg}", flush=True)


@contextlib.contextmanager
def _maybe_quiet():
    """Swallow stdout/stderr unless ESMC_DEBUG=1. Keeps the fork's noisy `... LOAD REPORT / classifier.* MISSING`
    block (benign base-rebuild output) out of the log. Exceptions still propagate."""
    if _DEBUG:
        yield
        return
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        yield


def resolve_size(model: str | None) -> str:
    """Normalise a UI model string (e.g. 'esmc-300m', 'biohub/esmc-600m-2024-12') to one of {"300m", "600m", "6b"}.
    Default 600m."""
    if model is None or not str(model).strip():
        return "600m"
    key = str(model).strip().lower()
    for size in ("300m", "600m", "6b"):
        if size in key:
            return size
    raise ValueError(f"Unknown ESMC model {model!r}; expected a 300m/600m/6b variant")


def ensure_hf_checkpoint(size: str, model_cls: Literal["mlm", "base"] = "mlm") -> pathlib.Path:
    """Path of the HF-format safetensors directory for `size`, converted from the public .pth at image build."""
    cache_dir = HF_CACHE_ROOT / f"{size}-{model_cls}"
    if (cache_dir / "config.json").exists() and any(cache_dir.glob("*.safetensors")):
        print(f"[esmc_utils] using HF checkpoint at {cache_dir}", flush=True)
        return cache_dir
    hint = (
        "the 6B backbone is not offered or baked in this tool (use esmc-300m or esmc-600m)"
        if size == "6b"
        else f"it is converted from the public .pth at image build into {HF_CACHE_ROOT} (ESMC_HF_CACHE); "
        "was this image built with the Dockerfile in this repo?"
    )
    raise FileNotFoundError(f"ESMC {size} checkpoint not found at {cache_dir}: {hint}")


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(device: torch.device) -> torch.dtype:
    """bf16 on CUDA, fp32 elsewhere. Parity with reference esm is verified in fp32; bf16 is empirically safe on L40S."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def normalize_sequence(seq: str) -> str:
    """Map UI chain-break convention (`:`) to ESMC native (`|`). Idempotent."""
    return seq.replace(":", "|")


# -- LoRA target modules ------------------------------------------------------
# ESMC's fused QKV lives in `esmc.transformer.blocks.{N}.attn.layernorm_qkv.1`; output projection in
# `...attn.out_proj`; FFN in `...ffn.{1,3}`. The default PEFT target_modules `["query","key","value","dense"]`
# (ESM-2 naming) matches nothing, so LoRA would be a no-op. Use these names instead.
LORA_TARGET_MODULE_SUFFIXES = (
    "layernorm_qkv.1",
    "out_proj",
    "ffn.1",
    "ffn.3",
)


def resolve_lora_target_modules(model: torch.nn.Module) -> list[str]:
    """Collect full param names ending in any of `LORA_TARGET_MODULE_SUFFIXES`."""
    names: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        for suf in LORA_TARGET_MODULE_SUFFIXES:
            if name.endswith(suf):
                names.append(name)
                break
    return names


def _import_esmc_modeling():
    """Import the ESMC model code with the transformers fork's `No checkpoint found for ...forward` stdout spam (its
    auto_docstring decorator prints one line per class at import) kept out of the log; every other line is re-printed."""
    import sys

    if "transformers.models.esmc.modeling_esmc" in sys.modules:
        return sys.modules["transformers.models.esmc.modeling_esmc"]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        import transformers.models.esmc.modeling_esmc as mod
    for line in buf.getvalue().splitlines():
        if "No checkpoint found" in line:
            continue
        print(line, flush=True)
    return mod


def _force_pytorch_backbone() -> bool:
    """Pin the ESMC backbone to its pure-PyTorch modules before a finetune model is built.

    Two reasons: (1) LoRA target selection cannot see transformer_engine (TE) modules at all (TE's Linear is not an
    nn.Linear), and (2) train/serve consistency for a full finetune. A NO-OP unless transformer_engine is installed,
    which it is not in this image; it exists so installing TE cannot silently break finetune and inference.
    Returns True when it actually changed the flag.
    """
    try:
        _esmc_mod = _import_esmc_modeling()
    except Exception as exc:  # noqa: BLE001 - any import failure must be VISIBLE
        print(
            f"[esmc_utils] WARNING: could not import modeling_esmc to check the TE gate "
            f"({type(exc).__name__}: {exc}). If transformer_engine is installed, LoRA target "
            f"selection will find nothing.",
            flush=True,
        )
        return False
    # Fail loud rather than silently no-op if upstream renames the gate.
    if not hasattr(_esmc_mod, "_te_available"):
        print(
            "[esmc_utils] WARNING: modeling_esmc has no _te_available; cannot pin the "
            "pure-PyTorch backbone. If transformer_engine is installed, LoRA target "
            "selection will find nothing.",
            flush=True,
        )
        return False
    if not _esmc_mod._te_available:
        return False
    _esmc_mod._te_available = False
    print(
        "[esmc_utils] transformer_engine detected; pinning the pure-PyTorch ESMC "
        "backbone so LoRA target selection can match nn.Linear modules.",
        flush=True,
    )
    return True


def load_esmc_for_finetune(
    size: str,
    task_type: Literal["regression", "classification", "token-classification", "masked-lm"],
    num_labels: int | None = None,
    problem_type: str | None = None,
    device: torch.device | None = None,
):
    """Build an ESMC-family model wrapped with the head matching `task_type`. Returns (model, tokenizer).

    Float32 by default (training); the caller handles autocast. Always builds the pure-PyTorch backbone.
    """
    _force_pytorch_backbone()
    hf_dir = ensure_hf_checkpoint(size, model_cls="mlm")
    from transformers import (
        AutoModelForMaskedLM,
        AutoModelForSequenceClassification,
        AutoModelForTokenClassification,
        AutoTokenizer,
    )

    tok = AutoTokenizer.from_pretrained(str(hf_dir))
    device = device or pick_device()

    if task_type == "masked-lm":
        model = AutoModelForMaskedLM.from_pretrained(str(hf_dir))
    elif task_type == "regression":
        model = AutoModelForSequenceClassification.from_pretrained(
            str(hf_dir), num_labels=num_labels or 1, problem_type="regression"
        )
    elif task_type == "classification":
        if not num_labels:
            raise ValueError("num_labels is required for classification")
        model = AutoModelForSequenceClassification.from_pretrained(
            str(hf_dir),
            num_labels=num_labels,
            problem_type=problem_type or "single_label_classification",
        )
    elif task_type == "token-classification":
        if not num_labels:
            raise ValueError("num_labels is required for token-classification")
        model = AutoModelForTokenClassification.from_pretrained(str(hf_dir), num_labels=num_labels)
    else:
        raise ValueError(f"Unknown task_type {task_type!r}")

    return model.to(device), tok


def wrap_with_lora(
    model,
    task_type: Literal["regression", "classification", "token-classification", "masked-lm"],
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
):
    """Wrap `model` with a LoRA adapter targeting ESMC's real module names."""
    from peft import LoraConfig, TaskType, get_peft_model

    peft_task_type = {
        "regression": TaskType.SEQ_CLS,
        "classification": TaskType.SEQ_CLS,
        "token-classification": TaskType.TOKEN_CLS,
        "masked-lm": TaskType.FEATURE_EXTRACTION,
    }[task_type]

    # The base ESMC checkpoint is MLM-only, so classifier heads are freshly random-initialized. Keep them trainable
    # alongside LoRA; masked-lm uses the pretrained lm_head and needs no extra head handling.
    head_modules = {
        "regression": ["classifier"],
        "classification": ["classifier"],
        "token-classification": ["classifier"],
        "masked-lm": None,
    }[task_type]

    targets = resolve_lora_target_modules(model)
    # Exclude the prediction head from LoRA. The classifier's `out_proj` is a Linear ending in "out_proj", so it would
    # otherwise match LORA_TARGET_MODULE_SUFFIXES and get a LoRA adapter while ALSO being inside PEFT's automatic
    # ModulesToSaveWrapper for SEQ_CLS heads. Keep LoRA on the backbone only; the head trains via modules_to_save.
    head_names = head_modules or []
    targets = [t for t in targets if not any(h in t.split(".") for h in head_names)]
    if not targets:
        raise RuntimeError(
            "No LoRA target modules matched any of " f"{LORA_TARGET_MODULE_SUFFIXES!r} in {type(model).__name__}"
        )
    print(f"[esmc_utils] LoRA attaching to {len(targets)} backbone modules (rank={r}, alpha={alpha})", flush=True)

    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type=peft_task_type,
        target_modules=targets,
    )
    peft_model = get_peft_model(model, config)

    # Directly unfreeze the prediction head. Depending on PEFT version/task type this may be a plain module or an
    # automatic ModulesToSaveWrapper.
    if head_modules:
        n_unfrozen = 0
        for name, p in peft_model.named_parameters():
            if any(f".{h}." in f".{name}." for h in head_modules):
                p.requires_grad = True
                n_unfrozen += 1
        print(f"[esmc_utils] unfroze {n_unfrozen} head params {head_modules} (requires_grad=True)", flush=True)
    return peft_model


# -- save / load finetuned checkpoints ---------------------------------------

ARCH_FOR_TASK = {
    "regression": "ESMCForSequenceClassification",
    "classification": "ESMCForSequenceClassification",
    "token-classification": "ESMCForTokenClassification",
    "masked-lm": "ESMCForMaskedLM",
}


def save_finetuned(
    model,
    tokenizer,
    out_dir: pathlib.Path,
    *,
    size: str | None = None,
    task_type: str | None = None,
) -> None:
    """Save a finetuned ESMC checkpoint to `out_dir`.

    LoRA models are saved as an ADAPTER (LoRA deltas + the `modules_to_save` head), NOT a merged full model: upstream
    found `merge_and_unload()` ineffective on this backbone (the merged/reloaded model ran the base backbone, so the
    trained head saw uncalibrated embeddings and inference collapsed to ~0). A `config.json` (base architecture and
    num_labels) is still written, plus a small `esmc_adapter_meta.json` so the loader can rebuild the exact base
    backbone and re-apply the adapter with `PeftModel`. The tokenizer is saved in both layouts.
    """
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    is_peft = hasattr(model, "peft_config")
    if is_peft:
        _dbg("[esmc_utils] saving LoRA adapter (no merge)")
        model.save_pretrained(str(out_dir))
        if not (out_dir / "adapter_config.json").exists() or not (
            (out_dir / "adapter_model.safetensors").exists() or (out_dir / "adapter_model.bin").exists()
        ):
            raise RuntimeError(f"PEFT adapter save did not produce adapter files in {out_dir}")

        base = model.get_base_model()
        num_labels = int(getattr(base.config, "num_labels", 1) or 1)
        arch = ARCH_FOR_TASK.get(task_type or "", "ESMCForSequenceClassification")
        # Force the head architecture (the base was built from the MLM checkpoint, whose config says ESMCForMaskedLM).
        base.config.architectures = [arch]
        base.config.num_labels = num_labels
        base.config.to_json_file(str(out_dir / "config.json"))

        meta = {
            "esmc_adapter": True,
            "size": size,
            "task_type": task_type,
            "num_labels": num_labels,
        }
        with open(out_dir / "esmc_adapter_meta.json", "w") as f:
            json.dump(meta, f)
        _dbg(f"[esmc_utils] saved adapter + config to {out_dir} (meta={meta})")
    else:
        model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    _dbg(f"[esmc_utils] saved finetuned checkpoint dir to {out_dir}")


def load_finetuned_for_inference(checkpoint_dir, device, dtype):
    """Load a saved finetuned checkpoint for inference. Returns (model, tokenizer, arch, num_labels).

    Prefers the merge-free adapter layout (rebuild the base via load_esmc_for_finetune + PeftModel.from_pretrained);
    falls back to a full-model checkpoint.
    """
    checkpoint_dir = pathlib.Path(checkpoint_dir)
    from transformers import AutoTokenizer

    # Cover BOTH branches below: the adapter branch inherits this through `load_esmc_for_finetune`, but the full-model
    # branch builds its model directly with `cls.from_pretrained`.
    _force_pytorch_backbone()
    tok = AutoTokenizer.from_pretrained(str(checkpoint_dir))
    adapter_cfg = checkpoint_dir / "adapter_config.json"
    meta_path = checkpoint_dir / "esmc_adapter_meta.json"

    if adapter_cfg.exists() and meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        size = meta.get("size")
        task_type = meta.get("task_type")
        if not size or not task_type:
            raise RuntimeError(f"Adapter checkpoint at {checkpoint_dir} is missing size/task_type metadata: {meta}")
        num_labels = int(meta.get("num_labels", 1) or 1)
        # Quiet ONLY the base rebuild (the fork's benign `LOAD REPORT / classifier.* MISSING` noise); let
        # PeftModel.from_pretrained's warnings surface, they are real signal.
        # Build the base on CPU, apply the adapter, then move to the target device in the inference dtype, so the
        # single GPU materialisation is at bf16 rather than fp32.
        with _maybe_quiet():
            base, _ = load_esmc_for_finetune(
                size,
                task_type=task_type,
                num_labels=num_labels,
                device=torch.device("cpu"),
            )
        from peft import PeftModel

        model = PeftModel.from_pretrained(base, str(checkpoint_dir))
        model = model.to(device=device, dtype=dtype).eval()
        arch = ARCH_FOR_TASK.get(task_type, "ESMCForSequenceClassification")
        return model, tok, arch, num_labels

    # Full-model checkpoint.
    from transformers import (
        AutoConfig,
        AutoModelForMaskedLM,
        AutoModelForSequenceClassification,
        AutoModelForTokenClassification,
    )

    cfg = AutoConfig.from_pretrained(str(checkpoint_dir))
    arch = (cfg.architectures or [None])[0]
    cls = {
        "ESMCForSequenceClassification": AutoModelForSequenceClassification,
        "ESMCForTokenClassification": AutoModelForTokenClassification,
        "ESMCForMaskedLM": AutoModelForMaskedLM,
    }.get(arch)
    if cls is None:
        raise RuntimeError(f"Unsupported architecture {arch!r} in {checkpoint_dir}/config.json")
    model = cls.from_pretrained(str(checkpoint_dir)).to(device=device, dtype=dtype).eval()
    return model, tok, arch, int(getattr(cfg, "num_labels", 1) or 1)
