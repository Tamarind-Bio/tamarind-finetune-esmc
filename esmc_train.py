"""The esmc-finetune training path, carved out of the built-in multi-tool runner.

Vendored from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8:
  run_scripts/run_esmc.py   `run_finetune` (lines 496-769: data preparation, split, model + LoRA, HF Trainer, self-check)
  get_inputs.py             `esmc_finetune` (41050-41081: the input checks the built-in ran before the script)
  utils.py                  `require_numeric_target` (2058)
Everything that is not the esmc train path (embeddings, scan, inference, ESMFold2, ipSAE) is left behind.

Same algorithm, defaults and seeds as the built-in tool. The pieces are split into functions so `train.py` can put the
tracking hooks between them; nothing here imports `tamarind` or `tm_track`.
"""

from __future__ import annotations

import math
import os
import pathlib
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch

import esmc_utils as eu

TASK_TYPES = ("regression", "classification", "token-classification", "masked-lm")
# The form has no valBatchSize (the runner reads it from the environment, default 8).
DEFAULT_VAL_BATCH_SIZE = 8
# The Trainer's loss and accuracy skip this label (run_esmc.py:589-591 uses it for the special tokens); a user label of
# -100 is therefore a residue left out of training, as in the built-in.
IGNORE_LABEL = -100


class InputError(ValueError):
    """A problem with the user's input that they can fix (the built-in raised TamarindInputError)."""


@dataclass
class Prepared:
    size: str
    task_type: str
    training_mode: str
    sequence_col: str
    label_col: str
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    num_labels: int | None
    classes: list[str] | None
    hp: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------- input checks

def require_numeric_target(df: pd.DataFrame, column: str, run_kind: str = "a regression run") -> None:
    """Reject a training target column that holds any non-numeric value (utils.require_numeric_target)."""
    values = df[column]
    numeric = pd.to_numeric(values, errors="coerce")
    # inf/-inf parse as numbers but train on an infinite loss just the same.
    bad = values[(numeric.isna() | numeric.isin([float("inf"), float("-inf")])) & values.notna()]
    if len(bad):
        examples = ", ".join(sorted(set(bad.astype(str)))[:5])
        raise InputError(
            f"Property column '{column}' must contain only numbers for {run_kind}, "
            f"but {len(bad)} of {len(values)} value(s) are non-numeric (e.g. {examples}). "
            f"Pick a numeric column, or fix or remove those rows and resubmit."
        )


def read_training_csv(path: str | os.PathLike[str], sequence_col: str, label_col: str, task_type: str) -> pd.DataFrame:
    """get_inputs.esmc_finetune: parse, check the two columns, drop NaN rows, need at least 2 rows, numeric target."""
    try:
        df = pd.read_csv(path)
    except (pd.errors.ParserError, UnicodeDecodeError) as e:
        raise InputError(f"Could not parse training CSV: {e}") from e
    if sequence_col not in df.columns:
        raise InputError(f"sequenceColumn '{sequence_col}' not found in CSV. Available columns: {list(df.columns)}")
    if label_col not in df.columns:
        raise InputError(f"propertyColumn '{label_col}' not found in CSV. Available columns: {list(df.columns)}")
    df = df.dropna(subset=[sequence_col, label_col])
    if len(df) < 2:
        raise InputError(
            "Training CSV has fewer than 2 non-empty rows after dropping NaNs. "
            "ESMC finetune needs at least a handful of training examples."
        )
    # run_esmc.py casts the label with .astype(float) for regression: a categorical column would die there as a bare
    # "could not convert string to float".
    if task_type == "regression":
        require_numeric_target(df, label_col)
    return df


def parse_token_labels(df: pd.DataFrame, sequence_col: str, label_col: str) -> pd.Series:
    """Parse the per-residue labels of a token-classification table and check every row against its sequence.

    The built-in (run_esmc.py:549-553, with the pad and truncate in `tokenize`, :586-592) accepted any label count: fewer
    labels left the tail of the sequence unlabelled and extra labels were dropped, so a data-entry mistake trained on
    wrong or missing supervision without a word. The count is checked here against the UNTRUNCATED sequence (`maxLength`
    truncation happens later and is not an error).

    Labels are class ids: a negative one is rejected (it is out of range for the head and would crash the loss), except
    `IGNORE_LABEL` (-100), the Trainer's own ignore index, which the built-in turned into a masked residue and so stays.

    A row fits with one label per character of the normalised sequence, or one per residue (the characters that are
    not a chain break `|`); they are the same number for a single chain. The built-in aligns label i to token i in
    both cases, so a multi-chain row with residue labels only shifts the labels after the chain break: that built-in
    defect is kept (it would change what such a run trains on, see the README), and every row that fit before still does.
    """
    parsed: list[list[int]] = []
    bad_values: list[str] = []
    bad_counts: list[str] = []
    bad_ids: list[str] = []
    for sequence, text in zip(df[sequence_col], df[label_col].astype(str)):
        try:
            labels = [int(x) for x in text.split(",")]
        except ValueError:
            bad_values.append(f"'{text[:40]}' for {sequence[:12]}...")
            parsed.append([])
            continue
        n_chars = len(sequence)
        n_residues = n_chars - sequence.count("|")
        if len(labels) not in (n_chars, n_residues):
            expected = f"{n_residues}" if n_residues == n_chars else f"{n_residues} ({n_chars} if each ':' has one)"
            bad_counts.append(f"{sequence[:12]}... has {len(labels)} labels, expected {expected}")
        if any(label < 0 and label != IGNORE_LABEL for label in labels):
            bad_ids.append(f"{sequence[:12]}... has {min(labels)}")
        parsed.append(labels)
    if bad_values:
        raise InputError(
            f"Property column '{label_col}' must hold comma-separated integer labels for token-classification, but "
            f"{len(bad_values)} of {len(df)} row(s) do not parse (e.g. {'; '.join(bad_values[:3])}). "
            f"Fix or remove those rows and resubmit."
        )
    if bad_counts:
        raise InputError(
            f"Property column '{label_col}' must hold exactly one label per residue for token-classification, but "
            f"{len(bad_counts)} of {len(df)} row(s) have the wrong number of labels (e.g. {'; '.join(bad_counts[:3])}). "
            f"Fix or remove those rows and resubmit."
        )
    if bad_ids:
        raise InputError(
            f"Property column '{label_col}' holds a negative class label for token-classification in {len(bad_ids)} of "
            f"{len(df)} row(s) (e.g. {'; '.join(bad_ids[:3])}). Class ids are 0 or higher (a negative id is out of "
            f"range for the classifier head); {IGNORE_LABEL} is the one negative accepted, it leaves that residue out "
            f"of training and accuracy. Fix or remove those rows and resubmit."
        )
    if max(max(labels) for labels in parsed) < 0:
        raise InputError(
            f"Property column '{label_col}' has no class label for token-classification: every label is "
            f"{IGNORE_LABEL} (ignored). Label at least one residue with a class id of 0 or higher."
        )
    return pd.Series(parsed, index=df.index, dtype=object)


def check_regression_validation(val_labels: pd.Series, *, n_rows: int, seed: int) -> None:
    """Reject a regression run whose validation split cannot be scored.

    The score the run is ranked on is the Spearman correlation of the held-out 20% (`val_score`), which is undefined
    for fewer than two rows and for rows that all carry one label. Then `val/score` is missing from every epoch, the
    Trainer's own best-epoch pick never fires (a NaN never beats the best) and the platform has no objective to choose
    a checkpoint by. The built-in trained such a run anyway and reported no score.
    """
    if len(val_labels) < 2:
        raise InputError(
            f"A regression run scores the model on 20% of the rows with a Spearman correlation, which needs at least "
            f"2 of them; {n_rows} rows leave {len(val_labels)}. Provide at least 6 rows."
        )
    if val_labels.nunique() < 2:
        raise InputError(
            f"The {len(val_labels)} validation rows of this regression run (a seeded 20% split, seed {seed}) all have "
            f"the label {val_labels.iloc[0]}, so the Spearman correlation is undefined and no epoch can be scored. "
            f"Provide more rows or a label that varies, or change the seed."
        )


def require_supervised_tokens(partitions: dict[str, Any], *, seed: int, max_length: int) -> None:
    """Reject a token-classification split in which a partition has no supervised residue.

    `partitions` maps a name ("training", "validation") to its tokenised label rows (specials, padding, ignored labels
    and everything past `maxLength` are -100). A training partition without one gives a NaN loss in every batch and a
    validation partition without one gives an accuracy over an empty mask (NaN), so no epoch can be scored. -100 is
    accepted in the input (the built-in does too), which makes this reachable: the seeded 80/20 split can send every
    labelled residue to one side. Checked on the tokenised rows, so truncation is counted exactly.
    """
    reasons = {"training": "its loss is NaN", "validation": "its accuracy is undefined, so no epoch can be scored"}
    empty = [
        name for name, rows in partitions.items()
        if not any(label != IGNORE_LABEL for row in rows for label in row)
    ]
    if empty:
        raise InputError(
            "Token-classification needs a residue with a class label in both parts of the seeded 80/20 split (seed "
            f"{seed}), but {' and '.join(f'the {name} part' for name in empty)} "
            f"{'has' if len(empty) == 1 else 'have'} none: every label in it is {IGNORE_LABEL} or lies beyond "
            f"maxLength {max_length}, so " + " and ".join(reasons[name] for name in empty) + ". Label more "
            "residues, raise maxLength, or change the seed."
        )


# ----------------------------------------------------------------------------------------------- data preparation

def prepare(
    *,
    csv_path: str | os.PathLike[str],
    base_model: str | None,
    task_type: str,
    training_mode: str,
    sequence_col: str,
    label_col: str,
    seed: int,
    hp: dict[str, Any] | None = None,
) -> Prepared:
    """run_finetune lines 507-564: size, label preparation per task type, and the seeded 80/20 split."""
    from sklearn.model_selection import train_test_split

    size = eu.resolve_size(base_model)
    task_type = (task_type or "regression").lower()
    if task_type not in TASK_TYPES:
        raise ValueError(f"Unknown taskType {task_type!r}")

    df = read_training_csv(csv_path, sequence_col, label_col, task_type)
    df = df.dropna(subset=[sequence_col, label_col]).reset_index(drop=True)
    df[sequence_col] = df[sequence_col].astype(str).map(eu.normalize_sequence)

    # Task-type specific label prep.
    num_labels: int | None = None
    classes: list[str] | None = None
    if task_type == "classification":
        classes = sorted(df[label_col].astype(str).unique().tolist())
        class_to_idx = {c: i for i, c in enumerate(classes)}
        df["__label__"] = df[label_col].astype(str).map(class_to_idx)
        num_labels = len(classes)
        if num_labels < 2:
            raise InputError(
                f"Classification needs at least 2 different classes in '{label_col}', but every one of the "
                f"{len(df)} rows is '{classes[0]}'. A single class gives a head with one output and a loss of zero, "
                f"and the trained model would return a raw score instead of class probabilities."
            )
        eu.log(f"classification: {num_labels} classes -> {classes}")
    elif task_type == "token-classification":
        # Per-residue labels as a string like "0,1,0,1,...".
        labels_lists = parse_token_labels(df, sequence_col, label_col)
        df["__label__"] = labels_lists
        num_labels = max(max(ls) for ls in labels_lists) + 1
    elif task_type == "regression":
        df["__label__"] = df[label_col].astype(float)
        num_labels = 1
    # masked-lm: the collator produces labels from input_ids with dynamic masking

    train_df, val_df = train_test_split(df, test_size=0.2, random_state=seed)
    if task_type == "regression":
        check_regression_validation(val_df["__label__"], n_rows=len(df), seed=seed)
    return Prepared(
        size=size,
        task_type=task_type,
        training_mode=training_mode,
        sequence_col=sequence_col,
        label_col=label_col,
        train_df=train_df,
        val_df=val_df,
        num_labels=num_labels,
        classes=classes,
        hp=dict(hp or {}),
    )


# ----------------------------------------------------------------------------------------------- score

def val_score(task_type: str, eval_metrics: dict[str, Any]) -> float | None:
    """The task-agnostic, higher-is-better validation score the platform ranks on.

    regression -> spearman; classification and token-classification -> accuracy; masked-lm -> negative loss. These are
    exactly the metrics (and directions) the built-in picked its best epoch with (run_esmc.py:631-641), so the
    best checkpoint by this score is the epoch `load_best_model_at_end` keeps. None when the metric is not finite.
    """
    if task_type == "masked-lm":
        raw, sign = eval_metrics.get("eval_loss"), -1.0
    elif task_type == "regression":
        raw, sign = eval_metrics.get("eval_spearman"), 1.0
    else:
        raw, sign = eval_metrics.get("eval_accuracy"), 1.0
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return None
    return sign * number if math.isfinite(number) else None


def to_val_metrics(task_type: str, raw: dict[str, Any]) -> dict[str, float]:
    """`eval_*` Trainer metrics -> `val/*` names, plus `val/score`. Non-finite values are dropped."""
    skip = {"runtime", "samples_per_second", "steps_per_second", "model_preparation_time"}
    out: dict[str, float] = {}
    for key, value in raw.items():
        if str(key).startswith("eval_") and str(key)[5:] not in skip:
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                out[f"val/{str(key)[5:]}"] = number
    score = val_score(task_type, raw)
    if score is not None:
        out["val/score"] = score
    return out


# ----------------------------------------------------------------------------------------------- trainer

def total_optimizer_steps(n_train: int, batch_size: int, grad_accum: int, epochs: int) -> int:
    per_epoch = max(1, math.ceil(math.ceil(n_train / max(1, batch_size)) / max(1, grad_accum)))
    return per_epoch * max(1, epochs)


def make_mlm_collator(tok):
    """The built-in's masked-LM collator (15% dynamic masking, run_esmc.py:643-644) plus one guarantee: a batch never ends
    up with no masked token.

    The stock collator masks each token independently, so a batch can come out with every label -100 (a batch of two
    8-residue rows 8% of the time, two 1-residue rows 72%); the loss over it is NaN (measured), the Trainer averages the
    evaluation losses and `eval_loss` / `val/score` vanish for that epoch. When that happens ONE random eligible token of
    the batch is masked (replaced by the mask token, label = the original token). A batch that already has a masked token
    is returned untouched, so a run on realistic sequences trains exactly as the built-in does.
    """
    from transformers import DataCollatorForLanguageModeling

    class AtLeastOneMaskCollator(DataCollatorForLanguageModeling):
        def torch_call(self, examples):
            batch = super().torch_call(examples)
            labels = batch["labels"]
            if bool((labels != -100).any()):
                return batch
            input_ids = batch["input_ids"]
            special = torch.tensor(
                [self.tokenizer.get_special_tokens_mask(row, already_has_special_tokens=True) for row in input_ids.tolist()],
                dtype=torch.bool,
            )
            eligible = (~special).nonzero()
            if len(eligible) == 0:  # nothing but special tokens: no residue to mask
                return batch
            row, col = eligible[torch.randint(len(eligible), (1,)).item()].tolist()
            labels[row, col] = input_ids[row, col]
            input_ids[row, col] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)
            return batch

    return AtLeastOneMaskCollator(tok, mlm=True, mlm_probability=0.15)


def build_trainer(prep: Prepared, hp: dict[str, Any], callbacks: list[Any] | None = None):
    """run_finetune lines 566-693: model, dropout, LoRA, tokenised datasets, TrainingArguments, Trainer."""
    from datasets import Dataset
    from transformers import (
        DataCollatorForTokenClassification,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    task_type = prep.task_type
    sequence_col = prep.sequence_col
    epochs = int(hp["epochs"])
    lr = float(hp["learningRate"])
    batch_size = int(hp["batchSize"])
    grad_accum = int(hp["gradientAccumulation"])
    dropout = float(hp["dropout"])
    seed = int(hp["seed"])
    lora_rank = int(hp["loraRank"])
    max_length = int(hp["maxLength"])
    use_lora = str(prep.training_mode).lower() == "lora"
    val_batch_size = int(os.environ.get("valBatchSize", str(DEFAULT_VAL_BATCH_SIZE)))

    device = eu.pick_device()
    model, tok = eu.load_esmc_for_finetune(prep.size, task_type=task_type, num_labels=prep.num_labels, device=device)
    # Apply dropout to the classifier head if present (mirrors plm-finetune behaviour).
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Dropout) and "classifier" in name:
            module.p = dropout

    if use_lora:
        model = eu.wrap_with_lora(model, task_type=task_type, r=lora_rank, alpha=lora_rank * 2)
        if hasattr(model, "print_trainable_parameters"):
            model.print_trainable_parameters()

    def tokenize(batch):
        enc = tok(batch[sequence_col], truncation=True, max_length=max_length, padding=False)
        if task_type == "masked-lm":
            # DataCollatorForLanguageModeling does dynamic 15% masking per batch and produces `labels` on the fly;
            # we must NOT set labels here.
            return enc
        if task_type == "token-classification":
            labels_out = []
            for ids, lbls in zip(enc["input_ids"], batch["__label__"]):
                # Pad/truncate labels to match input_ids; specials get -100.
                padded = [-100] + list(lbls[: len(ids) - 2]) + [-100]
                padded += [-100] * (len(ids) - len(padded))
                labels_out.append(padded[: len(ids)])
            enc["labels"] = labels_out
        else:
            enc["labels"] = batch["__label__"]
        return enc

    train_df, val_df = prep.train_df, prep.val_df
    train_ds = Dataset.from_pandas(train_df).map(
        tokenize, batched=True, remove_columns=[c for c in train_df.columns if c != "__label__"]
    )
    val_ds = Dataset.from_pandas(val_df).map(
        tokenize, batched=True, remove_columns=[c for c in val_df.columns if c != "__label__"]
    )

    if task_type == "token-classification":
        require_supervised_tokens(
            {"training": train_ds["labels"], "validation": val_ds["labels"]}, seed=seed, max_length=max_length
        )

    def compute_metrics(eval_pred):
        from scipy.stats import spearmanr

        preds, labels = eval_pred
        # ESMCForSequenceClassification (return_dict=True at eval) returns ESMCSequenceClassifierOutput(logits=...,
        # last_hidden_state=...). The Trainer extracts predictions as a tuple in that case: first element is logits.
        if isinstance(preds, tuple):
            preds = preds[0]
        if task_type == "regression":
            preds = preds.squeeze(-1) if preds.ndim > 1 else preds
            rho, _ = spearmanr(preds, labels)
            return {"spearman": float(rho)}
        if task_type == "classification":
            acc = (preds.argmax(-1) == labels).mean()
            return {"accuracy": float(acc)}
        if task_type == "token-classification":
            mask = labels != -100
            acc = (preds.argmax(-1)[mask] == labels[mask]).mean()
            return {"accuracy": float(acc)}
        return {}

    def keep_logits(logits, labels):
        # The ESMC sequence and token heads return (logits, last_hidden_state), and the Trainer would cache BOTH for the
        # whole validation set before compute_metrics runs: a [n, length, d_model] tensor per evaluation (about 2.3 MB
        # per length-1024 example at 600M) that nothing reads. Keep the logits only; the metrics see the same values.
        return logits[0] if isinstance(logits, (tuple, list)) else logits

    # Best-metric tracking: for MLM fall back to eval_loss (lower is better); regression = spearman,
    # classification/token-cls = accuracy.
    if task_type == "masked-lm":
        metric_for_best, greater_is_better = "eval_loss", False
    elif task_type == "regression":
        metric_for_best, greater_is_better = "spearman", True
    else:
        metric_for_best, greater_is_better = "accuracy", True

    if task_type == "masked-lm":
        data_collator = make_mlm_collator(tok)
    elif task_type == "token-classification":
        # DataCollatorWithPadding pads input_ids/attention_mask but NOT labels: mixed-length batches then fail
        # tensorization. ForTokenClassification pads `labels` with -100 so loss correctly masks padding/special tokens.
        data_collator = DataCollatorForTokenClassification(tok)
    else:
        data_collator = DataCollatorWithPadding(tok)

    # Trainer scratch dir is outside the run's output so `save_strategy="epoch"` checkpoints do not get swept into
    # the upload. `load_best_model_at_end=True` reloads the best weights into `model` in memory when training ends.
    trainer_scratch = pathlib.Path(os.environ.get("TMPDIR") or "/tmp") / "esmc_trainer"
    if trainer_scratch.exists():
        shutil.rmtree(trainer_scratch)
    trainer_scratch.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(trainer_scratch),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=val_batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=metric_for_best,
        greater_is_better=greater_is_better,
        logging_steps=10,
        bf16=device.type == "cuda" and torch.cuda.is_bf16_supported(),
        seed=seed,
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        data_collator=data_collator,
        compute_metrics=compute_metrics if task_type != "masked-lm" else None,
        preprocess_logits_for_metrics=keep_logits,
        callbacks=callbacks or None,
    )
    return trainer, tok, device


# ----------------------------------------------------------------------------------------------- save / self-check

def write_classes(out_dir: pathlib.Path, classes: list[str] | None) -> None:
    """classes.json: the class order the inference side names its probability columns with."""
    if classes is not None:
        import json

        with open(pathlib.Path(out_dir) / "classes.json", "w") as f:
            json.dump({"classes": classes}, f)


def save_artifact(model, tokenizer, out_dir: pathlib.Path, prep: Prepared) -> None:
    """The COMPLETE loadable artifact for one checkpoint: adapter (or full weights) + config + esmc_adapter_meta.json +
    tokenizer (`save_finetuned`) + classes.json. Every `tm.checkpoint` directory gets all of it, so the directory the
    platform registers needs nothing else."""
    eu.save_finetuned(model, tokenizer, out_dir, size=prep.size, task_type=prep.task_type)
    write_classes(out_dir, prep.classes)


def selfcheck_baseline(trainer, tok, prep: Prepared, device, max_length: int):
    """run_finetune lines 711-725: predictions of the in-memory model on 5 validation rows, in the INFERENCE dtype so
    the comparison after a save/reload is apples-to-apples. Regression only (as in the built-in)."""
    rows = []
    if prep.task_type == "regression":
        trainer.model.to(dtype=eu.pick_dtype(device)).eval()
        sample = prep.val_df.head(5)
        with torch.no_grad():
            for seq, lab in zip(sample[prep.sequence_col], sample[prep.label_col]):
                ids = tok(str(seq), return_tensors="pt", truncation=True, max_length=max_length)["input_ids"].to(device)
                pred = trainer.model(input_ids=ids).logits[0].float().item()
                rows.append((str(seq), float(lab), float(pred)))
    return rows


def selfcheck_reload(trainer, tok, prep: Prepared, rows, device, max_length: int) -> None:
    """run_finetune lines 727-763: save, reload through the SAME loader the predictor uses, and confirm the reload
    reproduces the in-memory predictions. Guards against the save/reload regressions that once shipped ~0-scale
    models. Raises SystemExit(1) on a collapse. (The built-in also deleted out/model; here the caller deletes the
    recorded checkpoints, see train.py.)"""
    if not rows:
        return
    with tempfile.TemporaryDirectory(prefix="esmc_selfcheck_") as tmp:
        scratch = pathlib.Path(tmp) / "model"
        save_artifact(trainer.model, tok, scratch, prep)
        rl, rtok, _, _ = eu.load_finetuned_for_inference(scratch, device, eu.pick_dtype(device))
        diffs = []
        with torch.no_grad():
            for seq, lab, before in rows:
                ids = rtok(seq, return_tensors="pt", truncation=True, max_length=max_length)["input_ids"].to(device)
                after = float(rl(input_ids=ids).logits[0].float().item())
                diffs.append(abs(after - before))
                if eu._DEBUG:
                    eu.log(f"[selfcheck] label={lab:.3f} pre_save={before:.3f} reloaded={after:.3f} diff={abs(after - before):.4g}")
    max_diff = max(diffs)
    scale = max(1.0, max(abs(row[2]) for row in rows))
    # Collapse-only gate: a correct reload matches within bf16 noise (<~5% of scale); the failure we guard against is
    # the reloaded model not reproducing at all (~0 output -> diff ~= scale). Half-scale cleanly separates the two.
    if (not np.isfinite(max_diff)) or (max_diff > 0.5 * scale):
        eu.log(
            "ERROR: retrained model failed post-save validation: the saved checkpoint did not reproduce its "
            "training predictions on reload; not registering this model. Please re-run or contact support."
        )
        raise SystemExit(1)
