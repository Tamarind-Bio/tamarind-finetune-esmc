"""Build-time patch: let the four ESMC task models accept `inputs_embeds=None`.

PEFT's sequence- and token-classification wrappers call `base_model(input_ids=..., attention_mask=..., inputs_embeds=None,
...)`; the ESMC forward signatures do not take it, so LoRA finetuning fails with a TypeError. The patch only adds the
parameter (after `attention_mask`, in all four `forward` signatures); the forward bodies never read it. Idempotent.

Same patch the built-in ESMC image applies (an inline RUN there); the assertion fails the build if the model file ever
drifts from the four expected anchors.
"""

import transformers.models.esmc.modeling_esmc as m

path = m.__file__
with open(path) as handle:
    src = handle.read()
anchor = "        attention_mask: Optional[torch.Tensor] = None,\n"
added = "        inputs_embeds: Optional[torch.FloatTensor] = None,\n"
assert src.count(anchor) == 4, f"expected 4 attention_mask anchors, got {src.count(anchor)} (upstream drifted)"
if "inputs_embeds" not in src:
    with open(path, "w") as handle:
        handle.write(src.replace(anchor, anchor + added))
print("inputs_embeds patch applied")

# Verified in a fresh process by the image's final build gate (a reload here would re-register the model classes).
