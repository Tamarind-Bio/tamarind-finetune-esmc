# ESMC Property Prediction (finetune)

Finetune ESM-C (300M or 600M) on your own labelled protein sequences on Tamarind, watch the loss and score curves live,
compare runs in Experiments, and run the trained model. Open source; fork it to change the training.

## What it trains

A copy of ESM-C (`esmc-300m` or `esmc-600m`) adapted with LoRA (default) or full finetuning, for one of four tasks:

| Task type | Labels in the property column | Head |
|---|---|---|
| `regression` | a number per sequence | one output |
| `classification` | a class name per sequence | one output per class |
| `token-classification` | comma-separated integer labels, one per residue (`0,1,0,2,...`) | per-residue classifier |
| `masked-lm` | ignored (the column must still exist) | the pretrained LM head, domain adaptation |

**Inputs.** `csvFile`: a CSV with a sequence column and a property column. `sequenceColumn` and `propertyColumn`: the
column names (defaults `sequence` and `label`). Rows with an empty sequence or label are dropped, at least 2 rows must
remain, and a regression label must be numeric. A `:` in a sequence is read as a chain break (`|`).
A `classification` run needs at least 2 different classes. A `regression` run is scored on a seeded 20% validation split
with a Spearman correlation, so it needs at least 6 rows and that split must hold 2 or more different labels.
For `token-classification` every row must have exactly one integer label per residue; a row with a different number of
labels, or a label that is not an integer, is rejected before training (the built-in tool accepted any count and silently
padded or dropped labels). A label is a class id of 0 or higher; `-100` (the Trainer's ignore index) leaves that residue
out of training and accuracy, as in the built-in tool, and any other negative number is rejected. Both parts of the 80/20
split must keep at least one residue with a class label (after `maxLength` truncation), or the run stops before training: an
all-ignored part has a NaN loss or accuracy. Labels are matched to the
characters of the sequence in order, and a chain break is one position of its own: in a multi-chain row the labels after
the `:` shift by one unless the row also carries a label for the `:` (which then trains the break token as that class).
Rows with residue labels only are accepted, as in the built-in tool, but are shifted. Example:

```csv
sequence,label
MKTAYIAKQRQISFVKSHFSRQ,0.82
MKLVFFAEDVGSNKGAIIGLM,1.37
```

## Settings

Hyperparameters (the form settings of the built-in tool that change training; also sweep axes):

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `esmcModel` | `esmc-300m` / `esmc-600m` | `esmc-600m` | the pretrained ESMC backbone to finetune (6B is not available) |
| `trainingMode` | `LoRA` / `Full` | `LoRA` | LoRA adapter, or finetune every weight |
| `epochs` | int | 20 | passes over the training set |
| `learningRate` | float | 3e-4 | peak learning rate (the Trainer's default linear decay, no warmup) |
| `batchSize` | int | 2 | per-device batch size |
| `gradientAccumulation` | int | 4 | micro-batches per optimizer step |
| `loraRank` | int | 8 | LoRA rank (alpha is twice the rank); ignored when `trainingMode` is `Full` |
| `dropout` | float | 0.1 | dropout of the classifier head (not of the LoRA adapter) |
| `maxLength` | int | 1024 | sequences are truncated to this many tokens |
| `seed` | int | 42 | training seed, **and the seed of the 80/20 split**: a different `seed` is a different validation set, so do not sweep it and compare the scores |

Inputs (not hyperparameters): `taskType` (default `regression`), `csvFile`, `sequenceColumn`, `propertyColumn`. The numeric bounds above are sanity bounds added here; the
built-in form had none.

## What it reports

* Live, every 10 optimizer steps (thinned to stay under 2,000 points): `train/loss`, `train/lr`, `train/grad_norm`, `epoch`.
* Every epoch, on the validation split: `val/loss` and `val/spearman` (regression) or `val/accuracy` (classification and
  token classification); masked-LM has `val/loss` only.
* `val/score`, one task-agnostic higher-is-better number the platform ranks on: Spearman (regression), accuracy
  (classification, token classification) or **negative** validation loss (masked-LM). These are the metrics the built-in
  tool picked its best epoch with, so the best checkpoint by `val/score` is the epoch it kept.
* Checkpoints: the best epoch by `val/score` (max), registered as the model.
* Final: the best epoch is reloaded and re-evaluated (as the built-in did), logged at the best step and as `final/*`.
  A non-finite value (for example the Spearman of constant predictions) is dropped, not written as `NaN`.
* Datasets: train and validation fingerprints (`tm.log_dataset`, keyed on the sequence and label columns).

**No test split and no held-out score.** The 20% validation split picks the epoch and also reports the score, exactly as
in the built-in tool, so the reported `val/*` numbers are optimistic. Runs are ranked on the validation score.

**The split is a plain random 80/20, not stratified** (the built-in's `train_test_split` with the seed). In a classification
set with a rare class, all of its rows can land in validation (the head never sees it in training) or none can (the accuracy
never tests it); with few rows of a class, check both parts in the recorded datasets or try another `seed`.

## Serving the model

`@tm.predictor` (L40S, 24Gi), models trained by this tool only. Inputs: `csvFile` (a CSV with a sequence column) and
`sequenceColumn`. Output `predictions.csv`: every input column plus

* regression: `predicted`, the raw model output;
* classification: one probability column per class plus `Predicted Class`;
* token classification: `Predicted Class`, comma-joined label ids per residue (a string, so it is not in the numeric
  `predicted` column; the built-in wrote it to `predicted`);
* masked-LM: `predicted`, the mean negative log-likelihood of the sequence under one unmasked pass.

`predicted` (declared a number) and `Predicted Class` (declared a string) are both declared columns, so every row carries
both; the one that does not apply to the model's task is empty. A class probability never replaces another column: a class named like an input column, or named
`predicted` or `Predicted Class`, gets its probability in `<class>_probability`. An input column that is itself called
`predicted` or `Predicted Class` is replaced by the prediction, as in the built-in tool. Rows are returned for every non-empty sequence, one forward pass per sequence.
The sequence column of the output holds the normalised sequence (a `:` chain break comes back as `|`), as in the built-in
tool; every other input column is returned as read.
Known behaviour carried over: prediction truncates at 4,096 tokens while training truncates at `maxLength` (default 1,024).

## Differences from the built-in Tamarind tool

* **Renamed setting.** `baseModel` is `esmcModel` here, and a hyperparameter (so a sweep can compare the two sizes): the platform reads a submit that sets `baseModel` (or `model`, `modelId`,
  `trainingJob`, `task`) as attaching a finetuned model, so a tool with a predictor cannot use those names.
* **Best epoch ships.** The built-in shipped the best epoch too (`load_best_model_at_end`); the difference is that the
  model is now saved through `tm.checkpoint` at every improving epoch, and the platform registers the best by `val/score`.
  A Full finetune of 600M writes about 2.4 GB per improving checkpoint (LoRA: a few MB); once a checkpoint is fully recorded
  the one it supersedes is deleted, so one checkpoint directory is on disk (two while the next is being written). Only a
  scored epoch supersedes: an epoch with no `val/score` (a regression epoch with constant predictions has no Spearman) is
  still checkpointed so the run always has one, but the scored best stays on disk beside it.
* **Conversion of the base weights moved to image build.** The built-in converted the public `.pth` to Hugging Face
  safetensors on first use at run time into a cache under `/home/ubuntu`; here it happens once in the Dockerfile
  (`docker/convert_esmc.py`), under `/opt/esmc/hf`.
* **Public sources.** The model code is the `transformers` commit `ef32577f55da19a4989cd7b22e004dc43a4998cb` from the
  public `evolutionaryscale/transformers` repository (the built-in image installs the same commit from
  `Biohub/transformers`, which now returns 404), plus the same `inputs_embeds` patch. flash-attn 2.7.4.post1 and peft 0.19.1
  are the built-in image's versions.
* **torch is not the built-in image's.** This image has torch 2.6.0 (cu124) and no `transformer_engine`. The deployed built-in
  image (`esmc:2.2.1-sm120-rc1`, the tag `tamarind-t2-platform` pins for `esmc-finetune`) has torch 2.11.0 (cu130), esm 3.4.0
  and `transformer_engine` 2.15.0; the built-in finetune pins the pure-PyTorch backbone, so `transformer_engine` is not what
  trains there. The two tools are therefore not guaranteed to give identical numbers for the same data and seed, and the
  torch version is one of the differences that has not been ruled out as the reason.
* **Memory and time.** 24Gi and L40S as before; `timeout_hours` is 16, the platform's default cap for the built-in tool.
  There is no epoch cap (the built-in had none).
* **Not carried over:** the built-in wrote `out/history.json` and `out/metrics.json` (unfiltered, so it could carry
  `NaN` and `eval_runtime`); the live series and the final summary replace them. The 6B backbone (not offered by the
  built-in form) is not in the image. Debug-only helper prints are dropped.
* **Token-label counts are checked.** The built-in tool accepted any number of labels per row and padded or dropped the
  difference without a message; here a row whose label count fits neither the residues nor the characters (see Inputs) stops
  the run with an error naming the rows. Rows that fit train exactly as before.
* **Runs that cannot train or be scored are rejected.** Before training, the run stops with an error naming the problem for a
  classification set with a single class (the built-in trained a one-output head whose loss is zero, and the model then
  returned a raw score instead of class probabilities), a token-classification label below 0 other than `-100` (out of
  range for the head, it crashes the loss) or with no class label at all, and a regression set whose validation split has
  fewer than 2 rows or only one distinct label (the Spearman score is undefined, so no epoch can be ranked). Every input
  that trained and was scored before trains exactly as before.
* **Validation keeps only the logits.** The sequence and token heads also return a hidden state per residue, which the
  Trainer would hold for the whole validation set; it is dropped before caching, so a large validation set no longer fills
  the GPU. The metrics see the same logits.
* **Token labels are a string column.** The predictor declares `predicted` a number, which pipelines read as a score, so
  the per-residue label ids of a token-classification model (`0,1,2,...`) go in the declared string column `Predicted Class`
  instead of `predicted` (where the built-in wrote them).
* **Split with no labelled residue.** A token-classification run whose seeded 80/20 split leaves one part without a single
  labelled residue (only possible with `-100` labels or labels beyond `maxLength`) stops with an error before training; the
  built-in trained on a NaN loss or scored a NaN accuracy.
* **Masked-LM batches always have a masked token.** The built-in's collator masks each token with probability 0.15, so a
  batch of short sequences can come out with nothing masked (8% of batches of two 8-residue rows, 72% of two 1-residue
  rows); the loss over it is NaN, which drops `val/loss` and `val/score` for that epoch. Here such a batch gets one random
  residue masked; every batch that already has a masked token is exactly the built-in's.
* **Class probability columns.** The built-in wrote a probability column under the class name even when an input column had
  that name (two columns with one header); here the probability is written as `<class>_probability` instead.
* **Self-check.** The built-in re-loaded the saved model after training (regression only) and deleted it if the
  reload did not reproduce the predictions. The same check runs here; on failure the run exits 1 and the recorded
  checkpoints are deleted.
* Adapter weights are saved in training precision (fp32) at each improving epoch; the built-in saved regression adapters
  after casting to bf16. Prediction casts to bf16 on GPU either way.

## Upstream and licences

* Model code: `transformers` (Apache-2.0) at commit `ef32577f55da19a4989cd7b22e004dc43a4998cb`, 4.57.6, which adds
  `models/esmc` (Copyright Biohub, Apache-2.0 headers). The `esm` package (MIT, Copyright 2026 Chan Zuckerberg Biohub) is
  not used by this tool.
* Weights: `biohub/esmc-300m-2024-12` and `biohub/esmc-600m-2024-12` on Hugging Face, revisions
  `7f10b20ae75017b2dbc884070e03434515709a8d` and `e4d83bc7e10fd55c92e598e545f4a76bf04a6e5c`, files sha256-checked at build.
  Their model cards list the licences `mit` and `other`; the `other` link points at a third-party-libraries notice. Tamarind's
  own catalogue describes the weights as "Cambrian Open License". **These statements differ and need a human read before
  the repository or an image holding the weights is published.**
* `docker/convert_esmc.py`: Tamarind's own converter (Apache-2.0).
* Finetuning method: LoRA through `peft` (Apache-2.0).

## Develop locally (CPU, no Docker)

The smoke test builds a tiny random-weight ESMC (the real weights are 1.3 and 2.3 GB) and runs the real training path,
the predictor and the conformance checker on it. It needs torch, the `transformers` commit above with
`docker/patch_esmc_inputs_embeds.py` applied, peft, datasets, scikit-learn and the SDK; see `.github/workflows/ci.yml`.

```bash
python -m pytest tests -q
python dev/check_conformance.py tamarind_run --objective val/score:max --require-file tamarind_sidecar.json --source train.py
```

`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
