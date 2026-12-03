"""The esmc-inference path, carved out of the built-in multi-tool runner, for the `@tm.predictor` in train.py.

Vendored from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8:
  run_scripts/run_esmc.py   `run_inference` (lines 777-845)
  get_inputs.py             `esmc_inference` (41083-41121: the input checks the built-in ran before the script)
The artifact directory the platform hands the predictor is the registered checkpoint exactly as training wrote it
(adapter or full weights, config.json, esmc_adapter_meta.json, tokenizer, classes.json), so nothing is read from a
model row; the base ESMC weights come from the image ($ESMC_HF_CACHE).
"""

from __future__ import annotations

import json
import os
import pathlib
from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch

import esmc_utils as eu

# run_inference truncates at 4096 tokens while training truncates at `maxLength` (default 1024): a sequence between
# the two is scored on more context than the model saw. Kept as in the built-in (see README, "Known behaviour").
INFERENCE_MAX_LENGTH = 4096


class InputError(ValueError):
    """A problem with the user's input that they can fix (the built-in raised TamarindInputError)."""


@dataclass
class Loaded:
    model: Any
    tok: Any
    arch: str
    num_labels: int
    class_names: list[str] | None
    device: torch.device


def load(checkpoint_dir: str | os.PathLike[str]) -> Loaded:
    """run_inference lines 781-807: rebuild the base + apply the adapter (or load the full model), read classes.json."""
    checkpoint_dir = pathlib.Path(checkpoint_dir)
    if not (checkpoint_dir / "config.json").exists():
        raise FileNotFoundError(f"Finetuned model not found at {checkpoint_dir}")

    device = eu.pick_device()
    dtype = eu.pick_dtype(device)
    # Shared loader: merge-free adapter checkpoints rebuild the base + apply the LoRA via PeftModel (same path as the
    # training-time self-check); full-model checkpoints load directly.
    model, tok, arch, num_labels = eu.load_finetuned_for_inference(checkpoint_dir, device, dtype)
    eu.log(f"esmc-inference: arch={arch} device={device} dtype={dtype} num_labels={num_labels}")

    # Load classes if this was a classification finetune.
    class_names: list[str] | None = None
    classes_file = checkpoint_dir / "classes.json"
    if classes_file.exists():
        try:
            with open(classes_file) as f:
                class_names = json.load(f).get("classes")
        except (json.JSONDecodeError, OSError):
            class_names = None
    return Loaded(model=model, tok=tok, arch=arch, num_labels=num_labels, class_names=class_names, device=device)


def read_input_table(csv_path: str | os.PathLike[str], sequence_col: str) -> pd.DataFrame:
    """get_inputs.esmc_inference lines 41105-41119 plus run_inference lines 795-798."""
    try:
        df = pd.read_csv(csv_path)
    except (pd.errors.ParserError, UnicodeDecodeError) as e:
        raise InputError(f"Could not parse input CSV: {e}") from e
    if sequence_col not in df.columns:
        raise InputError(f"sequenceColumn '{sequence_col}' not found in CSV. Available columns: {list(df.columns)}")
    df = df.dropna(subset=[sequence_col])
    if len(df) == 0:
        raise InputError(f"No non-empty rows in '{sequence_col}'.")
    df = df.reset_index(drop=True)
    df[sequence_col] = df[sequence_col].astype(str).map(eu.normalize_sequence)
    return df


def predict_table(ld: Loaded, df: pd.DataFrame, sequence_col: str) -> list[dict[str, Any]]:
    """run_inference lines 809-845. One sequence per forward pass. Returns one dict per input row: every input column
    (NaN as empty; the sequence column holds the normalised sequence, `:` written as `|`, as the built-in's output does)
    plus the prediction columns:

      regression               predicted (float; the model's raw output)
      classification           one probability column per class (named from classes.json, else class_i) + Predicted Class
      token-classification     Predicted Class = comma-joined integer label ids per residue (a string, so not in the
                               numeric `predicted` column; the built-in wrote it to `predicted`)
      masked-lm                predicted = mean negative log-likelihood of the input under one unmasked forward pass

    `predicted` (declared a number) and `Predicted Class` (declared a string) are both declared by the predictor, so a
    row carries both keys; the one that does not apply to the model's task is None (an empty cell). Every value in a
    column therefore matches its declared type.
    """
    preds: list[Any] = []
    with torch.no_grad():
        for j, seq in enumerate(df[sequence_col]):
            if j % 50 == 0 and j > 0:
                eu.log(f"  ({j}/{len(df)}) ...")
            ids = ld.tok(seq, return_tensors="pt", truncation=True, max_length=INFERENCE_MAX_LENGTH)["input_ids"]
            ids = ids.to(ld.device)
            out = ld.model(input_ids=ids)
            if ld.arch == "ESMCForSequenceClassification":
                logits = out.logits[0].float().cpu()
                if ld.num_labels == 1:
                    preds.append(float(logits.item()))
                else:
                    probs = logits.softmax(-1)
                    labels = ld.class_names or [f"class_{i}" for i in range(ld.num_labels)]
                    preds.append({labels[i]: float(p) for i, p in enumerate(probs)})
            elif ld.arch == "ESMCForTokenClassification":
                logits = out.logits[0, 1:-1].float().cpu()  # strip <cls>/<eos>
                labels_i = logits.argmax(-1).tolist()
                preds.append(",".join(map(str, labels_i)))
            elif ld.arch == "ESMCForMaskedLM":
                logits = out.logits[0, 1:-1].float().cpu()
                # pseudo-perplexity style: mean negative log-likelihood against the input.
                token_ids = ids[0, 1:-1].cpu()
                lp = torch.log_softmax(logits, dim=-1)
                nll = -lp[range(len(token_ids)), token_ids].mean()
                preds.append(float(nll))

    classification = ld.arch == "ESMCForSequenceClassification" and ld.num_labels > 1
    rows = build_rows(df, preds, classification, per_residue=ld.arch == "ESMCForTokenClassification")
    eu.log(f"esmc-inference done: {len(rows)} predictions")
    return rows


PREDICTION_COLUMNS = ("predicted", "Predicted Class")


def probability_columns(classes: list[str], input_columns: list[str]) -> dict[str, str]:
    """The output column of each class probability: the class name, unless that name is already taken.

    Taken means an input column (the predictor returns every input column untouched) or one of the two prediction
    columns. A class that collides is written as `<class>_probability` (then `_probability_2`, ...) so neither the
    input value nor the score is lost; the built-in's `pd.concat` kept both under the same header, which a CSV reader
    cannot tell apart. Classes that do not collide keep their name, so the usual output is unchanged.
    """
    taken = set(input_columns) | set(PREDICTION_COLUMNS)
    columns = {name: name for name in classes if name not in taken}
    taken |= set(columns)
    for name in classes:
        if name in columns:
            continue
        candidate, n = f"{name}_probability", 2
        while candidate in taken:
            candidate, n = f"{name}_probability_{n}", n + 1
        columns[name] = candidate
        taken.add(candidate)
    return columns


def build_rows(
    df: pd.DataFrame, preds: list[Any], classification: bool, per_residue: bool = False
) -> list[dict[str, Any]]:
    """One output row per input row: every input column (NaN as empty), then the prediction columns.

    `per_residue` is a token-classification model: its prediction is a string of label ids, so it goes in the string
    column `Predicted Class` and `predicted` (declared a number) stays empty.

    An input column that is itself named `predicted` or `Predicted Class` is replaced by the prediction, as in the
    built-in (`df.assign(predicted=...)`); a class probability never replaces an input column (see `probability_columns`).
    """
    base_rows = df.astype(object).where(df.notna(), None).to_dict("records")
    columns = probability_columns(list(preds[0]), list(df.columns)) if classification and preds else {}
    rows: list[dict[str, Any]] = []
    for base, pred in zip(base_rows, preds):
        row = dict(base)
        if classification:
            for name, probability in pred.items():
                row[columns[name]] = probability
            row["Predicted Class"] = str(max(pred, key=pred.get))
            row["predicted"] = None
        elif per_residue:
            row["predicted"] = None
            row["Predicted Class"] = pred
        else:
            row["predicted"] = pred
            row["Predicted Class"] = None
        rows.append(row)
    return rows
