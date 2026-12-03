# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `third_party/Transformers-fork-LICENSE-Apache-2.0.txt` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| transformers fork (evolutionaryscale/transformers) | Apache-2.0 | https://github.com/evolutionaryscale/transformers | licence text in `third_party/Transformers-fork-LICENSE-Apache-2.0.txt`; its model files carry Copyright 2026 Biohub, Apache-2.0 headers |
| PEFT (huggingface/peft) | Apache-2.0 | https://github.com/huggingface/peft | licence text in `third_party/PEFT-LICENSE-Apache-2.0.txt` |
| `docker/convert_esmc.py` | Apache-2.0 (header) | written by Tamarind |  |
| ESMC 300M and 600M weights (biohub/esmc-300m-2024-12, biohub/esmc-600m-2024-12) | MIT, Copyright 2026 Chan Zuckerberg Biohub, Inc.: the Biohub/esm README says "These models are available under the MIT license" and its `LICENSE.md` is the MIT text. The Hugging Face cards list tags `mit` and `other`, and their `license_link` leads to a list of third-party library licences (not weight terms), so the `other` tag reads as those libraries. Biohub also asks users to follow its Acceptable Use Policy (https://biohub.org/acceptable-use-policy/). | https://github.com/Biohub/esm | weights; not stored in this repository. Licence text in `third_party/ESM-Biohub-LICENSE-MIT.md`. Checked 2026-12-03 against the Biohub/esm README, LICENSE.md and the card metadata. Not verified: Tamarind's own tool metadata says Cambrian Open License (the cards no longer mention it; the 2024-12 weights were first released by EvolutionaryScale), so confirm with Biohub if this goes public. |
