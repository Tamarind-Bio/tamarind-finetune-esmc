"""ESMC property prediction finetuning on Tamarind.

Port of the built-in esmc-finetune and esmc-inference (tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8:
run_scripts/run_esmc.py `run_finetune` / `run_inference`, run_scripts/esmc_utils.py), reporting through tm_track.
The training and prediction code lives in esmc_train.py, esmc_predict.py and esmc_utils.py; this file holds the
decorators (the platform reads them without importing the file, so every argument is a literal) and the hooks.

`python train.py` trains; with TAMARIND_MODE=predict the SDK serves the @tm.predictor class below instead.
"""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

import tamarind as tm

import tm_track


class NewestCheckpointOnly:
    """Keeps only the newest improving checkpoint directory on disk.

    Every improving epoch writes a complete model (about 2.4 GB for a Full 600M run) into its own directory through
    tm.checkpoint, and the SDK's own tidy-up leaves the previous one beside the new one (it must, while the new save may still
    fail). A checkpoint that has been fully recorded beats every earlier one on the objective, so the earlier ones are only
    disk: `discard_superseded` deletes them once the new one is complete, and never the one just written.
    """

    def __init__(self) -> None:
        self._written: list[Path] = []

    def wrap(self, save_fn):
        """A save_fn that remembers the directory once the model has been written into it."""

        def save(model, tokenizer, path) -> None:
            try:
                save_fn(model, tokenizer, path)
            except BaseException:
                # tm.checkpoint recorded this directory before the write began: half a model would win on the objective.
                shutil.rmtree(path, ignore_errors=True)
                raise
            self._written.append(Path(path))

        return save

    def discard_superseded(self) -> None:
        while len(self._written) > 1:
            shutil.rmtree(self._written.pop(0), ignore_errors=True)


def prune_callback(keeper: NewestCheckpointOnly):
    """A Trainer callback that runs AFTER tm_track's (callbacks run in the order they are passed), i.e. after the checkpoint,
    its sidecar and its file check are all done, and then deletes what that checkpoint superseded."""
    from transformers import TrainerCallback

    class PruneCallback(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            # tm_track checkpoints an evaluation that carries no objective (a constant-prediction regression epoch has no
            # Spearman) so a run always has one. That checkpoint beats nothing: only a SCORED, saved checkpoint supersedes
            # the earlier ones, and the scored best stays on disk until a better scored one is complete.
            score = (metrics or {}).get("eval_score")
            if isinstance(score, (int, float)) and math.isfinite(score):
                keeper.discard_superseded()

    return PruneCallback()


@tm.training_run(
    gpu="L40S",
    memory="24Gi",
    cpu=3,
    timeout_hours=16,
    hyperparameters={
        # The base model is a hyperparameter, not a plain input, so a sweep can compare the two sizes.
        "esmcModel": tm.Choice(
            "esmc-600m",
            ["esmc-300m", "esmc-600m"],
            display_name="Base Model",
            description="Pretrained ESMC backbone to finetune. 6B finetune is not available.",
        ),
        "trainingMode": tm.Choice("LoRA", ["LoRA", "Full"]),
        "epochs": tm.Int(20, 1),
        "learningRate": tm.Float(3e-4, 1e-9, 1.0),
        "batchSize": tm.Int(2, 1),
        "gradientAccumulation": tm.Int(4, 1),
        "loraRank": tm.Int(
            8, 1, conditionals=[{"otherSettingName": "trainingMode", "checkType": "equals", "otherSettingValue": "LoRA"}]
        ),
        "dropout": tm.Float(0.1, 0.0, 1.0),
        "maxLength": tm.Int(1024, 8),
        "seed": tm.Int(42, 0),
    },
    objective=("val/score", "max"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/score"},
        {"type": "curve", "metric": "val/loss"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "distribution", "metric": "val/score"},
        {"type": "scatter", "metric": "val/score", "x": "learningRate"},
    ],
)
def main():
    import numpy as np
    import torch
    from transformers import TrainerCallback

    import esmc_train as et
    import esmc_utils as eu

    hp = tm.hyperparameters()
    task_type = _setting("taskType", "regression").lower()
    sequence_col = _setting("sequenceColumn", "sequence")
    label_col = _setting("propertyColumn", "label")
    seed = int(hp["seed"])
    base_model = str(hp["esmcModel"])

    torch.manual_seed(seed)
    np.random.seed(seed)
    eu.log(
        f"esmc-finetune: size={eu.resolve_size(base_model)} task={task_type} mode={hp['trainingMode']} "
        f"epochs={hp['epochs']} lr={hp['learningRate']} batch={hp['batchSize']} "
        f"grad_accum={hp['gradientAccumulation']} seed={seed}"
    )

    prep = et.prepare(
        csv_path=_input_path("csvFile"),
        base_model=base_model,
        task_type=task_type,
        training_mode=str(hp["trainingMode"]),
        sequence_col=sequence_col,
        label_col=label_col,
        seed=seed,
        hp=hp,
    )
    # The split is seeded with the training `seed` (as in the built-in), so a different seed is a different
    # validation set. Report both sets so the platform can tell runs that were scored on different rows.
    key = [sequence_col, label_col]
    tm_track.log_dataset_safe(prep.train_df, role="train", key=key)
    tm_track.log_dataset_safe(prep.val_df, role="validation", key=key)

    # The public Hugging Face repos the image converts its weights from (Dockerfile), not the UI's "esmc-600m".
    # 6b is not baked (build_trainer refuses it), so it records nothing.
    tm.base_model({"300m": "biohub/esmc-300m-2024-12", "600m": "biohub/esmc-600m-2024-12"}.get(prep.size))

    # ---- reporting hooks -------------------------------------------------------------------------------------
    best = tm_track.Best("val/score", "max")  # mirrors the callback's own tracker: tells us the best step at the end

    class ScoreCallback(TrainerCallback):
        """Adds `eval_score`, the task-agnostic higher-is-better score, to each evaluation BEFORE tm_track's callback
        reads it (callbacks run in the order they are passed), and remembers the best step."""

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if metrics is None:
                return
            score = et.val_score(task_type, metrics)
            if score is not None:
                metrics["eval_score"] = score
                best.update({"val/score": score}, state.global_step)

    keeper = NewestCheckpointOnly()

    @keeper.wrap
    def save_fn(model, tokenizer, path: Path) -> None:
        et.save_artifact(model, tokenizer or tok, path, prep)

    sidecar = {
        "tool": "esmc-finetune",
        "format": 1,
        "base_model": f"esmc-{prep.size}",
        "size": prep.size,
        "task_type": task_type,
        "num_labels": prep.num_labels,
        "classes": prep.classes,
        "training_mode": prep.training_mode,
        "max_length_trained": int(hp["maxLength"]),
        "sequence_column": sequence_col,
        "hyperparameters": dict(hp),
    }
    total_steps = et.total_optimizer_steps(
        len(prep.train_df), int(hp["batchSize"]), int(hp["gradientAccumulation"]), int(hp["epochs"])
    )
    tm_callback = tm_track.hf_callback(
        objective=("val/score", "max"),
        save_fn=save_fn,
        sidecar=sidecar,
        stride=tm_track.Stride(total_steps=total_steps, max_points=2000),
    )
    score_callback = ScoreCallback()
    prune = prune_callback(keeper)

    trainer, tok, device = et.build_trainer(prep, hp, callbacks=[score_callback, tm_callback, prune])
    trainer.train()

    # The Trainer has reloaded the best epoch (`load_best_model_at_end`). Re-evaluate it, as the built-in did for
    # out/metrics.json. Detach the reporting callbacks first: the evaluation below would otherwise log a stray point
    # at the last step, and might record another checkpoint.
    trainer.remove_callback(score_callback)
    trainer.remove_callback(tm_callback)
    trainer.remove_callback(prune)
    final = et.to_val_metrics(task_type, trainer.evaluate())

    # Save/reload self-check of the best model, through the loader the predictor uses (regression runs only).
    rows = et.selfcheck_baseline(trainer, tok, prep, device, int(hp["maxLength"]))
    try:
        et.selfcheck_reload(trainer, tok, prep, rows, device, int(hp["maxLength"]))
    except SystemExit:
        # The built-in removed out/model so a model that failed validation was not registered; here the recorded
        # checkpoints are what would be registered.
        shutil.rmtree(Path(tm.run_dir()) / "checkpoints", ignore_errors=True)
        raise

    # No held-out test split exists (the validation set both picks the epoch and reports the score, as in the
    # built-in). Logged AT the best step so the registered model carries them; NaN/inf are dropped (the built-in
    # copied metrics.json unfiltered).
    tm_track.log_final(final, best_step=best.step)


@tm.predictor(
    gpu="L40S",
    memory="24Gi",
    task="score",
    inputs=[
        {
            "name": "csvFile",
            "type": "file",
            "extension": ["csv"],
            "required": True,
            "displayName": "Input Data (CSV)",
            "descr": "CSV with a sequence column. Every input column is returned with the predictions.",
        },
        {
            "name": "sequenceColumn",
            "type": "text",
            "required": True,
            "default": "sequence",
            "displayName": "Sequence Column",
            "descr": "Name of the CSV column containing amino-acid sequences.",
        },
    ],
    outputs={"predicted": "number", "Predicted Class": "string"},
)
class EsmcPredictor:
    """Serves a model trained by this tool. `predicted` (a number) is a regression value or a pseudo-perplexity
    (masked-lm); classification models return one probability column per class plus `Predicted Class` (a string), and
    token classification returns its comma-joined per-residue label ids in `Predicted Class` too. The column that does
    not apply to the model's task is empty."""

    def load(self, artifact_dir):
        import esmc_predict

        self._predict = esmc_predict
        self._loaded = esmc_predict.load(artifact_dir)

    def predict(self, inputs):
        sequence_col = str(inputs.get("sequenceColumn") or os.environ.get("sequenceColumn") or "sequence")
        csv_path = _resolve_path(inputs.get("csvFile") or os.environ.get("csvFile") or "")
        df = self._predict.read_input_table(csv_path, sequence_col)
        return self._predict.predict_table(self._loaded, df, sequence_col)


def _setting(name: str, default: str | None = None) -> str | None:
    """A scalar input: an environment variable of the same name (unset or empty -> default)."""
    value = os.environ.get(name)
    return default if value is None or value == "" else value


def _resolve_path(value: str) -> str:
    """A file input arrives as a path; if it is relative and missing, look for it under /app/inputs."""
    if not value:
        raise ValueError("no input file was provided")
    path = Path(value)
    if not path.exists() and not path.is_absolute() and (Path("/app/inputs") / value).exists():
        return str(Path("/app/inputs") / value)
    return str(path)


def _input_path(name: str) -> str:
    return _resolve_path(os.environ.get(name, ""))


if __name__ == "__main__":
    main()
