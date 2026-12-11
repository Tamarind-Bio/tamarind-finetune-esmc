"""Which settings are hyperparameters.

12/7 bug bash: a sweep could not include the ESMC base model, because it was declared as a plain input (config.json) and the
form only offers hyperparameters as sweep axes. Read from the source, as the platform reads the decorator: no import.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _hyperparameters() -> dict[str, ast.Call]:
    tree = ast.parse((ROOT / "train.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "training_run":
            for keyword in node.keywords:
                if keyword.arg == "hyperparameters":
                    return {key.value: value for key, value in zip(keyword.value.keys, keyword.value.values)}
    raise AssertionError("train.py has no @tm.training_run(hyperparameters=...)")


def test_the_base_model_is_a_hyperparameter_a_sweep_can_vary():
    spec = _hyperparameters()["esmcModel"]
    assert spec.func.attr == "Choice"
    default, options = (ast.literal_eval(argument) for argument in spec.args[:2])
    assert default == "esmc-600m"
    assert options == ["esmc-300m", "esmc-600m"]


def test_the_base_model_is_declared_once():
    # An input of the same name would put a second "Base Model" field on the form.
    inputs = [entry["name"] for entry in json.loads((ROOT / "config.json").read_text())["inputs"]]
    assert "esmcModel" not in inputs
    assert inputs == ["taskType", "csvFile", "sequenceColumn", "propertyColumn"]
