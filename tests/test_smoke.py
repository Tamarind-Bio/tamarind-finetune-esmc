"""CPU smoke: the REAL training path (data prep, split, LoRA / full finetuning, HF Trainer, tm_track hooks, save
function, self-check) and the REAL predictor, on a tiny fixture, then the conformance checker.

What is stubbed: the ESMC weights. A 2-layer, 64-wide ESMC with random weights is written in the converted layout
(`<ESMC_HF_CACHE>/300m-mlm`) with the transformers build that ships models/esmc, so everything downstream of the
checkpoint directory is the real code. The real 300M/600M weights (1.3 / 2.3 GB) are not exercised.

Needs torch, the transformers build that ships models/esmc (patched for inputs_embeds, see docker/), peft, datasets,
scikit-learn, pandas and the SDK at the pinned commit. Skipped when the esmc model code is not importable.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("datasets")
pytest.importorskip("tamarind.finetune")
esmc_modeling = pytest.importorskip("transformers.models.esmc.modeling_esmc")

AA = "ACDEFGHIKLMNPQRSTVWY"


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_conformance", ROOT / "dev" / "check_conformance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def tiny_hf(tmp_path_factory) -> Path:
    """A random-weight ESMC in the layout docker/convert_esmc.py writes: <cache>/300m-mlm/{config.json,model.safetensors}."""
    from transformers.models.esmc.configuration_esmc import ESMCConfig

    root = tmp_path_factory.mktemp("esmc_hf")
    out = root / "300m-mlm"
    import torch

    torch.manual_seed(0)
    config = ESMCConfig(d_model=64, n_heads=2, n_layers=2)
    config.architectures = ["ESMCForMaskedLM"]
    model = esmc_modeling.ESMCForMaskedLM(config)
    model.save_pretrained(out, safe_serialization=True)
    return root


def _write_csv(path: Path, task: str, n: int = 30) -> None:
    rng = random.Random(0)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seq", "y", "note"])
        for i in range(n):
            seq = "".join(rng.choice(AA) for _ in range(rng.randint(8, 14)))
            if task == "regression":
                label = round(rng.random() * 3 + (seq.count("A") * 0.2), 4)
            elif task == "classification":
                label = ["low", "mid", "high"][i % 3]
            elif task == "token-classification":
                label = ",".join(str(rng.randint(0, 2)) for _ in seq)
            else:
                label = "x"
            writer.writerow([seq, label, f"row{i}"])


@pytest.fixture
def env(tmp_path, monkeypatch, tiny_hf):
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", "")
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    monkeypatch.setenv("epochs", "2")
    monkeypatch.setenv("batchSize", "4")
    monkeypatch.setenv("gradientAccumulation", "1")
    monkeypatch.setenv("maxLength", "32")
    monkeypatch.setenv("loraRank", "2")
    monkeypatch.setenv("esmcModel", "esmc-300m")
    monkeypatch.setenv("sequenceColumn", "seq")
    monkeypatch.setenv("propertyColumn", "y")
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(str(ROOT))
    import esmc_utils

    monkeypatch.setattr(esmc_utils, "HF_CACHE_ROOT", tiny_hf)
    return tmp_path


def _train(env, monkeypatch, task: str, mode: str = "LoRA") -> Path:
    csv_path = env / f"train_{task}.csv"
    _write_csv(csv_path, task)
    monkeypatch.setenv("csvFile", str(csv_path))
    monkeypatch.setenv("taskType", task)
    monkeypatch.setenv("trainingMode", mode)
    import train

    train.main()
    return env / "run"


def _registered(run_dir: Path) -> Path:
    checker = _load_checker()
    records = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    pick = checker.chosen_checkpoint(records, ("val/score", "max"), run_dir)
    assert pick is not None, "no checkpoint would register"
    return Path(pick[0])


def _conformance(run_dir: Path, *require: str) -> subprocess.CompletedProcess:
    args = [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "val/score:max",
            "--require-file", "tamarind_sidecar.json", "--source", "train.py"]
    for name in require:
        args += ["--require-file", name]
    return subprocess.run(args, capture_output=True, text=True, cwd=ROOT, check=False)


def _predict(registered: Path, csv_path: Path, out: Path) -> list[dict]:
    done = subprocess.run(
        [sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "train.py:EsmcPredictor",
         "--weights", str(registered), "--input", f"csvFile={csv_path}", "--input", "sequenceColumn=seq",
         "--out", str(out)],
        capture_output=True, text=True, cwd=ROOT, check=False,
        env={**__import__("os").environ, "ESMC_HF_CACHE": str(_hf_root(registered))},
    )
    assert done.returncode == 0, done.stdout + done.stderr
    with out.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _hf_root(_registered_dir: Path) -> Path:
    import esmc_utils

    return esmc_utils.HF_CACHE_ROOT


def test_regression_lora_end_to_end(env, monkeypatch):
    import train as train_module

    pruned = []  # review round 5: the Trainer runs the superseded-checkpoint cleanup after every evaluation
    original = train_module.NewestCheckpointOnly.discard_superseded
    monkeypatch.setattr(train_module.NewestCheckpointOnly, "discard_superseded", lambda self: (pruned.append(1), original(self))[1])
    run_dir = _train(env, monkeypatch, "regression")
    assert len(pruned) == 2, "the cleanup callback is not wired into the Trainer (epochs=2: one call per evaluation)"
    out = _conformance(run_dir, "adapter_model.safetensors", "adapter_config.json", "esmc_adapter_meta.json", "config.json")
    assert out.returncode == 0, out.stdout + out.stderr

    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    names = {k for m in metrics for k in m}
    assert {"train/loss", "val/loss", "val/score", "val/spearman"} <= names
    assert any("final/val/score" in m for m in metrics), "no step-less final summary"
    assert not any(math.isnan(v) for m in metrics for v in m.values() if isinstance(v, float)), "NaN reached metrics.jsonl"
    assert (run_dir / "datasets.jsonl").exists()
    roles = {json.loads(line)["role"] for line in (run_dir / "datasets.jsonl").read_text().splitlines() if line.strip()}
    assert roles == {"train", "validation"}

    registered = _registered(run_dir)
    assert [p.name for p in (run_dir / "checkpoints").iterdir()] == [registered.name]  # only the registered one is on disk
    sidecar = json.loads((registered / "tamarind_sidecar.json").read_text())
    assert sidecar["task_type"] == "regression" and sidecar["size"] == "300m"
    assert (registered / "tokenizer_config.json").exists() or (registered / "special_tokens_map.json").exists()

    rows = _predict(registered, env / "train_regression.csv", env / "p.csv")
    assert len(rows) == 30
    assert {"seq", "y", "note", "predicted", "Predicted Class"} <= set(rows[0])
    assert all(r["predicted"] not in ("", None) for r in rows) and all(r["Predicted Class"] == "" for r in rows)


def test_classification_full_finetune_end_to_end(env, monkeypatch):
    run_dir = _train(env, monkeypatch, "classification", mode="Full")
    registered = _registered(run_dir)
    # a full finetune saves the whole model, not an adapter, and still carries classes.json + the sidecar
    assert (registered / "model.safetensors").exists() and (registered / "classes.json").exists()
    assert not (registered / "adapter_model.safetensors").exists()
    out = _conformance(run_dir, "model.safetensors", "classes.json", "config.json")
    assert out.returncode == 0, out.stdout + out.stderr
    assert json.loads((registered / "classes.json").read_text())["classes"] == ["high", "low", "mid"]

    rows = _predict(registered, env / "train_classification.csv", env / "p.csv")
    assert {"high", "low", "mid", "Predicted Class", "predicted"} <= set(rows[0])
    assert {r["Predicted Class"] for r in rows} <= {"high", "low", "mid"}
    assert all(abs(sum(float(r[c]) for c in ("high", "low", "mid")) - 1.0) < 1e-3 for r in rows)


def test_token_classification_lora(env, monkeypatch):
    run_dir = _train(env, monkeypatch, "token-classification")
    registered = _registered(run_dir)
    rows = _predict(registered, env / "train_token-classification.csv", env / "p.csv")
    first = rows[0]
    # one label per residue, in the declared STRING column; the numeric `predicted` stays empty (review round 3)
    assert len(first["Predicted Class"].split(",")) == len(first["seq"])
    assert all(r["predicted"] == "" for r in rows)


def test_masked_lm_lora_ranks_on_negative_loss(env, monkeypatch):
    run_dir = _train(env, monkeypatch, "masked-lm")
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    stepped = [m for m in metrics if m.get("step") is not None and "val/score" in m and "val/loss" in m]
    assert stepped and all(abs(m["val/score"] + m["val/loss"]) < 1e-9 for m in stepped)  # score = -loss
    registered = _registered(run_dir)
    rows = _predict(registered, env / "train_masked-lm.csv", env / "p.csv")
    assert all(float(r["predicted"]) > 0 for r in rows)  # mean negative log-likelihood


def test_inputs_are_checked_like_the_built_in(env, monkeypatch):
    import esmc_train

    bad = env / "bad.csv"
    bad.write_text("seq,y\nACDEF,IgG1\nACDEG,IgG2\n")
    with pytest.raises(esmc_train.InputError, match="must contain only numbers"):
        esmc_train.read_training_csv(bad, "seq", "y", "regression")
    with pytest.raises(esmc_train.InputError, match="not found in CSV"):
        esmc_train.read_training_csv(bad, "nope", "y", "regression")
    one = env / "one.csv"
    one.write_text("seq,y\nACDEF,1.0\n")
    with pytest.raises(esmc_train.InputError, match="fewer than 2"):
        esmc_train.read_training_csv(one, "seq", "y", "regression")


def test_val_score_is_the_built_ins_selection_metric():
    import esmc_train as et

    assert et.val_score("regression", {"eval_spearman": 0.5, "eval_loss": 9}) == 0.5
    assert et.val_score("classification", {"eval_accuracy": 0.75}) == 0.75
    assert et.val_score("token-classification", {"eval_accuracy": 0.6}) == 0.6
    assert et.val_score("masked-lm", {"eval_loss": 2.5}) == -2.5
    assert et.val_score("regression", {"eval_spearman": float("nan")}) is None  # constant predictions: not reported


# ------------------------------------------------------------------------------------------ review round 1 contracts

HP = {"epochs": 1, "learningRate": 3e-4, "batchSize": 4, "gradientAccumulation": 1, "dropout": 0.1, "seed": 42,
      "loraRank": 2, "maxLength": 32}


@pytest.mark.parametrize("task", ["regression", "classification", "token-classification"])
def test_validation_caches_logits_not_hidden_states(env, monkeypatch, task):
    """The sequence and token heads return (logits, last_hidden_state). The Trainer caches what the model returns for
    the whole validation set and hands it to compute_metrics, so a hidden state per example would fill the GPU."""
    import numpy as np

    import esmc_train as et

    csv_path = env / f"cache_{task}.csv"
    _write_csv(csv_path, task)
    prep = et.prepare(csv_path=csv_path, base_model="esmc-300m", task_type=task, training_mode="LoRA",
                      sequence_col="seq", label_col="y", seed=42, hp=HP)
    trainer, _tok, _device = et.build_trainer(prep, HP)
    seen = []

    def record(eval_pred):
        seen.append(eval_pred.predictions)
        return {}

    trainer.compute_metrics = record
    trainer.evaluate()
    assert len(seen) == 1
    assert isinstance(seen[0], np.ndarray), f"the Trainer cached {type(seen[0]).__name__}, not just the logits"
    assert seen[0].shape[-1] == prep.num_labels  # the head's width, not the model's d_model (64 here)


def _token_csv(path: Path, rows: list[tuple[str, str]]) -> Path:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seq", "y"])
        writer.writerows(rows)
    return path


FILLER = [("ACDEFGH", "0,1,0,1,0,1,0"), ("KLMNPQR", "1,1,0,0,1,0,1"), ("STVWYAC", "0,0,0,1,1,1,0")]


@pytest.mark.parametrize(
    "row, error",
    [
        pytest.param(("ACDEF", "0,1,0,1,0"), None, id="one label per residue"),
        pytest.param(("ACDEF", "0,1,0"), "has 3 labels, expected 5", id="fewer labels than residues"),
        pytest.param(("ACDEF", "0,1,0,1,0,1"), "has 6 labels, expected 5", id="more labels than residues"),
        pytest.param(("ACDEF", "0,x,0,1,0"), "do not parse", id="label that is not an integer"),
        pytest.param(("AC:DE", "0,1,0,1"), None, id="chain break, residue labels only (as the built-in)"),
        pytest.param(("AC:DE", "0,1,2,0,1"), None, id="chain break, one label per character"),
        pytest.param(("AC:DE", "0,1,0"), "has 3 labels, expected 4 (5 if each ':' has one)", id="chain break, too few"),
        # review round 2: a label is a class id (>= 0); -100 is the Trainer's ignore index and stays, as in the built-in
        pytest.param(("ACDEF", "0,1,-1,1,0"), "negative class label", id="negative class id"),
        pytest.param(("ACDEF", "0,-2,0,1,0"), "negative class label", id="negative class id, not the ignore index"),
        pytest.param(("ACDEF", "0,-100,0,1,0"), None, id="ignore index stays, as in the built-in"),
    ],
)
def test_token_labels_must_match_the_sequence(env, row, error):
    import esmc_train as et

    csv_path = _token_csv(env / "tok.csv", [*FILLER, row])
    kwargs = {"csv_path": csv_path, "base_model": "esmc-300m", "task_type": "token-classification",
              "training_mode": "LoRA", "sequence_col": "seq", "label_col": "y", "seed": 42}
    if error is None:
        prep = et.prepare(**kwargs)
        assert len(prep.train_df) + len(prep.val_df) == 4
    else:
        with pytest.raises(et.InputError, match=error.replace("(", r"\(").replace(")", r"\)")):
            et.prepare(**kwargs)


def _prepare(csv_path: Path, task: str):
    import esmc_train as et

    return et.prepare(csv_path=csv_path, base_model="esmc-300m", task_type=task, training_mode="LoRA",
                      sequence_col="seq", label_col="y", seed=42)


def _rows(n: int, label) -> list[tuple[str, str]]:
    return [("ACDEFGH", str(label(i))) for i in range(n)]


@pytest.mark.parametrize(
    "task, rows, error",
    [
        pytest.param("classification", _rows(6, lambda i: "IgG1"), "at least 2 different classes",
                     id="classification, one class"),
        pytest.param("classification", _rows(6, lambda i: ("a", "b")[i % 2]), None, id="classification, two classes"),
        pytest.param("regression", _rows(2, lambda i: i), "needs at least 2 of them", id="regression, 2 rows"),
        pytest.param("regression", _rows(5, lambda i: i), "needs at least 2 of them", id="regression, 5 rows"),
        pytest.param("regression", _rows(6, lambda i: i), None, id="regression, 6 rows"),
        pytest.param("regression", _rows(10, lambda i: 1.5), "all have the label 1.5",
                     id="regression, every validation label equal"),
        pytest.param("token-classification", [("ACDEF", "-100,-100,-100,-100,-100")] * 4, "no class label",
                     id="token-classification, every label ignored"),
    ],
)
def test_a_run_that_cannot_train_or_be_scored_is_rejected(env, task, rows, error):
    """review round 2: a single-class classification head (loss 0, the predictor returns a raw score), a regression
    validation split with fewer than 2 rows or one label (Spearman is NaN every epoch, so no val/score), and a
    token-classification set with no class label are refused before any model is built."""
    import esmc_train as et

    csv_path = _token_csv(env / "cannot_train.csv", rows)
    if error is None:
        prep = _prepare(csv_path, task)
        assert len(prep.train_df) + len(prep.val_df) == len(rows)
    else:
        with pytest.raises(et.InputError, match=error):
            _prepare(csv_path, task)


def test_only_the_newest_improving_checkpoint_stays_on_disk(env):
    """review round 5: every improving epoch writes a complete model (about 2.4 GB for a Full 600M run). The SDK's own tidy-up keeps the
    previous directory beside the new one (measured here: two directories after the second improving epoch without the keeper), so
    the keeper deletes what a fully recorded checkpoint supersedes: after two improving epochs exactly one directory is
    registrable, the better one; a worse epoch changes nothing; a save that fails leaves the previous one in place."""
    from types import SimpleNamespace

    import tm_track
    import train

    run = env / "run"
    keeper = train.NewestCheckpointOnly()
    fail = {"on": False}

    def save_fn(_model, _tokenizer, path):
        (path / "model.safetensors").write_bytes(b"weights")
        if fail["on"]:
            raise OSError("no space left on device")

    callback = tm_track.hf_callback(objective=("val/score", "max"), save_fn=keeper.wrap(save_fn), sidecar={"tool": "esmc-finetune"})
    prune = train.prune_callback(keeper)
    state = SimpleNamespace(global_step=0)

    def evaluate(step, score):
        state.global_step = step
        metrics = {"eval_score": score} if score is not None else {"eval_loss": 1.0}  # None: no objective this epoch
        callback.on_evaluate(None, state, None, metrics=metrics, model=None, processing_class=None)
        prune.on_evaluate(None, state, None, metrics=metrics)

    def on_disk():
        return sorted(p.name for p in (run / "checkpoints").iterdir() if any(p.iterdir()))

    evaluate(10, 0.1)
    assert on_disk() == ["step-00000010"]
    evaluate(20, 0.5)
    assert on_disk() == ["step-00000020"], "the superseded checkpoint is still on disk"
    evaluate(30, 0.4)  # worse: no checkpoint, nothing changes
    assert on_disk() == ["step-00000020"]
    fail["on"] = True
    with pytest.raises(OSError):
        evaluate(40, 0.9)  # the better epoch's save fails: the last good checkpoint stays, the half-written one goes
    assert on_disk() == ["step-00000020"]
    fail["on"] = False
    evaluate(50, 0.95)
    assert on_disk() == ["step-00000050"]
    records = [json.loads(line) for line in (run / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    chosen = _load_checker().chosen_checkpoint(records, ("val/score", "max"), run)
    assert Path(chosen[0]).name == "step-00000050" and (Path(chosen[0]) / "model.safetensors").is_file()
    assert (Path(chosen[0]) / "tamarind_sidecar.json").is_file()
    # review round 7: an evaluation with no score (a constant-prediction regression epoch has no Spearman) is still checkpointed
    # so a run always has one, but it supersedes nothing: the scored best stays until a better scored epoch is complete.
    evaluate(60, None)
    assert on_disk() == ["step-00000050", "step-00000060"], "an unscored checkpoint deleted the scored best"
    records = [json.loads(line) for line in (run / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    assert Path(_load_checker().chosen_checkpoint(records, ("val/score", "max"), run)[0]).name == "step-00000050"
    evaluate(70, 0.99)
    assert on_disk() == ["step-00000070"]


TOKEN_ROWS =[("ACDEFGH", "0,1,0,1,0,1,0"), ("KLMNPQR", "1,1,0,0,1,0,1"), ("STVWYAC", "0,0,0,1,1,1,0"),
              ("DEFGHIK", "2,1,0,1,2,1,0"), ("LMNPQRS", "0,2,0,1,1,0,2")]


@pytest.mark.parametrize("part", ["validation", "training"])
def test_token_split_must_leave_a_supervised_residue_in_both_parts(env, part):
    """review round 3: -100 is accepted in the input, so the seeded 80/20 split can send every labelled residue to one side.
    An all-ignored training part has a NaN loss (measured: torch gives nan), an all-ignored validation part a NaN accuracy."""
    import esmc_train as et

    kwargs = {"base_model": "esmc-300m", "task_type": "token-classification", "training_mode": "LoRA",
              "sequence_col": "seq", "label_col": "y", "seed": 42, "hp": HP}
    # which rows the split sends to validation (it depends on the row count and the seed only)
    val_rows = set(et.prepare(csv_path=_token_csv(env / "split.csv", TOKEN_ROWS), **kwargs).val_df.index)
    assert len(val_rows) == 1
    masked = [(seq, ",".join(["-100"] * len(seq))) if (i in val_rows) == (part == "validation") else (seq, labels)
              for i, (seq, labels) in enumerate(TOKEN_ROWS)]
    prep = et.prepare(csv_path=_token_csv(env / "masked.csv", masked), **kwargs)  # the whole-set check passes
    with pytest.raises(et.InputError, match=f"the {part} part has none"):
        et.build_trainer(prep, HP)
    # control: labels on both sides build a trainer
    et.build_trainer(et.prepare(csv_path=_token_csv(env / "ok.csv", TOKEN_ROWS), **kwargs), HP)


@pytest.mark.parametrize("sequences", [["A", "C"], ["ACDEFGHI", "KLMNPQRS"]], ids=["two 1-residue rows", "two 8-residue rows"])
def test_a_masked_lm_batch_always_has_a_masked_token_and_is_otherwise_the_built_ins(env, sequences):
    """review round 4: the built-in's collator masks each token with probability 0.15, so a batch of short rows often has no
    masked token and a NaN loss (measured), which drops eval_loss and val/score for that epoch. The Trainer's own collator now
    masks one token in such a batch and leaves every other batch exactly as the stock collator made it."""
    import torch
    from transformers import DataCollatorForLanguageModeling

    import esmc_train as et

    csv_path = env / "mlm.csv"
    _write_csv(csv_path, "masked-lm")
    prep = et.prepare(csv_path=csv_path, base_model="esmc-300m", task_type="masked-lm", training_mode="LoRA",
                      sequence_col="seq", label_col="y", seed=42, hp=HP)
    trainer, tok, _device = et.build_trainer(prep, HP)
    stock = DataCollatorForLanguageModeling(tok, mlm=True, mlm_probability=0.15)
    examples = [tok(seq) for seq in sequences]
    mask_id = tok.convert_tokens_to_ids(tok.mask_token)
    forced = 0
    for draw in range(200):
        torch.manual_seed(draw)
        before = stock([dict(e) for e in examples])
        torch.manual_seed(draw)
        after = trainer.data_collator([dict(e) for e in examples])
        if (before["labels"] != -100).any():
            assert torch.equal(before["input_ids"], after["input_ids"]) and torch.equal(before["labels"], after["labels"])
            continue
        forced += 1
        picked = (after["labels"] != -100).nonzero()
        assert len(picked) == 1, "an empty batch must get exactly one masked token"
        row, col = picked[0].tolist()
        assert after["input_ids"][row, col] == mask_id and after["labels"][row, col] == before["input_ids"][row, col]
        assert not tok.get_special_tokens_mask(before["input_ids"][row].tolist(), already_has_special_tokens=True)[col]
    assert forced, "no batch came out empty, so this draw proves nothing"


@pytest.mark.parametrize(
    "kind, prediction, classification, per_residue",
    [
        pytest.param("regression", 0.5, False, False, id="regression"),
        pytest.param("masked-lm", 1.25, False, False, id="masked-lm"),
        pytest.param("classification", {"a": 0.3, "b": 0.7}, True, False, id="classification"),
        pytest.param("token-classification", "0,1,2", False, True, id="token-classification"),
    ],
)
def test_prediction_columns_hold_their_declared_types(kind, prediction, classification, per_residue):
    """review round 3: the predictor declares `predicted` a number and `Predicted Class` a string (train.py outputs=...), and a
    pipeline reads the declared type. Token labels ("0,1,2") cannot be parsed as a number, so they go in the string column."""
    import pandas as pd

    import esmc_predict as ep

    [row] = ep.build_rows(pd.DataFrame({"seq": ["ACD"]}), [prediction], classification, per_residue)
    assert row["predicted"] is None or isinstance(row["predicted"], float), f"{kind}: {row['predicted']!r} is not a number"
    assert row["Predicted Class"] is None or isinstance(row["Predicted Class"], str)
    assert (row["predicted"] is None) != (row["Predicted Class"] is None), "exactly one of the two columns carries the prediction"


@pytest.mark.parametrize(
    "classes, inputs, columns",
    [
        pytest.param(["high", "low"], ["seq", "note"], {"high": "high", "low": "low"}, id="no collision, names kept"),
        pytest.param(["high", "low"], ["seq", "low"], {"high": "high", "low": "low_probability"}, id="input column"),
        pytest.param(["predicted", "x"], ["seq"], {"predicted": "predicted_probability", "x": "x"}, id="reserved"),
        pytest.param(["Predicted Class", "x"], ["seq"], {"Predicted Class": "Predicted Class_probability", "x": "x"},
                     id="reserved, second column"),
        pytest.param(["a", "a_probability"], ["a"], {"a": "a_probability_2", "a_probability": "a_probability"},
                     id="renamed column does not take another class's name"),
    ],
)
def test_class_probabilities_never_replace_input_or_prediction_columns(classes, inputs, columns):
    import pandas as pd

    import esmc_predict as ep

    assert ep.probability_columns(classes, inputs) == columns

    df = pd.DataFrame({name: [f"in_{name}"] for name in inputs})
    probs = {name: 1.0 / (i + 2) for i, name in enumerate(classes)}
    [row] = ep.build_rows(df, [probs], classification=True)
    for name in inputs:
        if name not in ep.PREDICTION_COLUMNS:
            assert row[name] == f"in_{name}", f"input column {name!r} was overwritten"
    for name, column in columns.items():
        assert row[column] == probs[name], f"probability of class {name!r} was lost"
    assert row["Predicted Class"] == classes[0] and row["predicted"] is None
