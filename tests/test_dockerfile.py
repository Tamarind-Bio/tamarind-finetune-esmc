"""Guards on the Dockerfile text. The image is built by the platform, not by this repo's CI, so these pin what a build
must keep doing; the build gate itself (a RUN in the Dockerfile) is what runs against the real image.

The failure they guard (staging, 2026-12-03, EKS g6e.2xlarge, both esmcModel values):
    FileNotFoundError: No such file or directory: /opt/esmc/hf/300m-mlm/model.safetensors
The file was there. `safetensors.save_file` writes it 0600 and the converter runs as root, so the file is owned by root
and unreadable by the uid the platform runs the tool as on EKS (1000, `RunAsUser` in the T2 pod spec); `os.path.isfile` and
`glob` still see it and `safetensors.safe_open` reports any open failure as FileNotFoundError. Modal runs the image's
default user (root: the image sets no USER and the Modal runner sets no uid), which is why only EKS failed.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOL_UID = 1000


def _instructions() -> list[tuple[str, str]]:
    """(KEYWORD, text) per Dockerfile instruction: continuation lines joined, comment lines dropped."""
    out: list[tuple[str, str]] = []
    buf: list[str] = []
    for raw in (ROOT / "Dockerfile").read_text().splitlines():
        line = raw.strip()
        if line.startswith("#") or (not buf and not line):
            continue
        continued = line.endswith("\\")
        buf.append(line[:-1].strip() if continued else line)
        if not continued:
            text = " ".join(buf)
            buf = []
            out.append((text.split(None, 1)[0].upper(), text))
    return out


@pytest.mark.parametrize("size", ["300m", "600m"])
def test_the_converted_weights_are_made_readable_in_the_run_that_writes_them(size):
    runs = [t for k, t in _instructions() if k == "RUN" and "convert_esmc.py" in t and f"--size {size} " in t]
    assert len(runs) == 1, f"expected exactly one RUN converting the {size} weights, found {len(runs)}"
    run = runs[0]
    out_dir = f"/opt/esmc/hf/{size}-mlm"
    after_convert = run[run.index("convert_esmc.py"):]
    # Same RUN, so the mode is part of the layer that holds the file: a later `chmod` on a file an earlier layer holds
    # copies it up into a new layer (another 1.3 / 2.3 GB). Only this size's directory, for the same reason.
    assert re.search(rf"chmod -R a\+rX {re.escape(out_dir)}(?![\w/.-])", after_convert), (
        f"the RUN that converts the {size} weights must `chmod -R a+rX {out_dir}` after convert_esmc.py "
        f"(safetensors writes model.safetensors 0600, root-owned; the tool runs as uid {TOOL_UID})"
    )


def test_the_build_gate_opens_the_weights_as_the_tool_uid():
    gates = [t for k, t in _instructions() if k == "RUN" and f"setuid({TOOL_UID})" in t]
    assert len(gates) == 1, f"expected one RUN that drops to uid {TOOL_UID}, found {len(gates)}"
    gate = gates[0]
    # The drop must come before the open, and the open must be the call that failed on EKS, for both sizes.
    assert gate.index(f"setuid({TOOL_UID})") < gate.index("safe_open("), "the uid drop must precede the open"
    assert "/opt/esmc/hf/%s-mlm/model.safetensors" in gate and "('300m', '600m')" in gate, (
        "the gate must open the model.safetensors of both the 300m and the 600m checkpoint"
    )
