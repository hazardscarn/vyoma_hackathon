"""Loads/unloads the AWQ+TorchAO int4-packed indic-parler-tts checkpoint.

Checkpoint weights are hosted on Hugging Face Hub (not stored in this repo -- the raw
state_dict is ~820MB, over GitHub's 100MB file limit): hazardscarn10/indic-parler-tts-awq-int4
-- a public, non-gated repo, no token needed.

The checkpoint is a raw `state_dict.pt`, not a directly-loadable `from_pretrained` directory --
`model.save_pretrained()` fails on models containing TorchAO's tensor-subclass weights
(`Int4TilePackedTo4dTensor`), so it falls back to a plain `torch.save(state_dict())`.
Reloading requires re-creating the packed tensor-subclass structure (via `quantize_()`) before
`load_state_dict()` can restore the checkpoint's actual int4 values onto it.

**Two hard-won correctness lessons, from two different incidents:**

1. **The skeleton's weight *values* before `quantize_()` don't matter, but the model's
   `generation_config` absolutely does.** An earlier version of this module built the
   pre-quantization skeleton from config alone (`ParlerTTSForConditionalGeneration(config)`,
   no weight download, to avoid needing the gated `ai4bharat/indic-parler-tts` repo). That
   produced silently broken audio -- 30+ seconds of near-silent output that never found a
   natural stopping point -- on some real inputs, while the same checkpoint loaded via
   `from_pretrained()` first (real base-model weights, then quantize, then overwrite via
   `load_state_dict`) worked correctly. Root-caused directly, not guessed: the actual cause
   had nothing to do with weight values or tensor-subclass reload correctness at all. HF's
   `from_pretrained()` auto-loads a `generation_config.json` (setting `do_sample=True`, the
   correct `eos_token_id`, etc.); plain `ParlerTTSForConditionalGeneration(config)` never
   does this, silently falling back to library defaults (effectively greedy decoding) --
   which degenerates into near-silent runaway output on this codec-token decoder. Confirmed
   directly: loading the checkpoint's own `generation_config.json` onto a skeleton built via
   `accelerate`'s `init_empty_weights()` (meta device -- no weight download of any kind, real
   or random) produces output numerically identical to the proven-correct `from_pretrained`
   path under matched seeds. **A "0 missing/0 unexpected keys" `load_state_dict` result says
   nothing about `generation_config`, since it isn't a model parameter or buffer at all** --
   this is a distinct, easy-to-miss gap from the state-dict-key-matching blind spot the first
   incident suggested.
2. **Whole-model pickling was investigated as an alternative and abandoned.** Serializing the
   full `nn.Module` (not just its `state_dict()`) was tried as a way to skip rebuilding the
   quantized structure at every load. It hit a reproducible `functools.partial` pickling
   error somewhere in the object graph that resisted isolation, including one inconsistent
   repro between two nominally-identical attempts -- not something to trust in a shipped
   deployment path. It also turned out to be unnecessary: the meta-device skeleton + explicit
   `generation_config` fix below is faster (~2-4s vs 20+ seconds building a real base model)
   and needs no base-model download or token at all.

This module now builds the model skeleton on a meta device from the checkpoint's own saved
`config.json` (via `accelerate.init_empty_weights()`) -- no base-model download, no gated
repo, no `hf_token`, and no `save_pretrained`/`from_pretrained` round trip of the ~2GB base
model. `load()` on the dev machine this was built on takes ~2-4s, versus ~24-26s when routing
through the base model's `from_pretrained()` (even with a warm Hugging Face cache -- that
time is disk I/O and model construction, not network). Re-verified against the identical real
test cases that caught the first incident (multiple languages, short and long text) plus a
seed-matched direct comparison against the proven-correct `from_pretrained` path -- outputs
matched exactly. Also re-verified through 3 full load/generate/unload cycles via this exact
class to confirm no VRAM leak across repeated load/unload (relevant for memory-constrained
deployment, e.g. sharing a Jetson with other models).

**No-internet / offline deployment**: `huggingface_hub` itself isn't really avoidable here --
`transformers`/`parler_tts` depend on it internally for local cache management even when
loading purely local files -- but *network calls at runtime* are avoidable. Two ways:
1. Run once with internet available to populate the local HF cache (or pre-copy a populated
   cache / this checkpoint's files onto the target device some other way), then set
   `HF_HUB_OFFLINE=1` before running again -- the `snapshot_download` call below will then use
   only the local cache and never touch the network, raising a clear error instead of hanging
   if it isn't cached.
2. Pass `checkpoint_dir=` (a local directory containing state_dict.pt, config.json, the
   tokenizers, etc.) to skip the Hugging Face Hub download entirely.

See TECHNICAL_REPORT.md section 9 for the full writeup.
"""
import os

import torch
import torch.nn as nn
from transformers import AutoTokenizer, GenerationConfig
from parler_tts import ParlerTTSForConditionalGeneration, ParlerTTSConfig
from torchao.quantization import quantize_, Int4WeightOnlyConfig
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download

CHECKPOINT_REPO_ID = "hazardscarn10/indic-parler-tts-awq-int4"
GROUP_SIZE = 64


def _quantized_linear_filter(module, fqn):
    # Every nn.Linear except the LM heads was packed. No need to reconstruct the AWQ
    # group/fold structure here: that was only needed to *compute* the quantized values
    # during quantization, not to know which layers hold them at reload time.
    return isinstance(module, nn.Linear) and "lm_heads" not in fqn


class QuantizedParlerTTS:
    """Owns the loaded model + tokenizers and their GPU memory.

    Usage:
        engine = QuantizedParlerTTS()
        engine.load()
        ...
        engine.unload()

    Or as a context manager:
        with QuantizedParlerTTS() as engine:
            ...
    """

    def __init__(self, checkpoint_repo_id=CHECKPOINT_REPO_ID, checkpoint_dir=None,
                 device=None, hf_cache_dir=None):
        self.checkpoint_repo_id = checkpoint_repo_id
        self.checkpoint_dir = checkpoint_dir  # local path override -- skips snapshot_download if set
        # torchao's quantize_() materializes some internal state on the qualified "cuda:0"
        # form specifically; a bare "cuda" here causes a device-mismatch error during
        # load_state_dict(assign=True) even though both refer to the same physical device.
        self.device = device or (f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
        if hf_cache_dir:
            os.environ["HF_HOME"] = str(hf_cache_dir)

        self.model = None
        self.tokenizer = None
        self.description_tokenizer = None

    @property
    def is_loaded(self):
        return self.model is not None

    def load(self):
        """Rebuild the quantized structure and load the checkpoint's weights onto it.
        No-op if already loaded. Downloads the checkpoint from Hugging Face Hub (cached
        after the first call, no token needed) unless `checkpoint_dir=` was passed to
        __init__, in which case that local directory is used directly and the Hub is never
        contacted at all. No base model download, ever."""
        if self.is_loaded:
            return

        checkpoint_dir = self.checkpoint_dir or snapshot_download(repo_id=self.checkpoint_repo_id)

        config = ParlerTTSConfig.from_pretrained(checkpoint_dir)
        with init_empty_weights():
            model = ParlerTTSForConditionalGeneration(config)
        model = model.to(torch.bfloat16)
        quantize_(
            model,
            Int4WeightOnlyConfig(group_size=GROUP_SIZE, int4_packing_format="tile_packed_to_4d"),
            filter_fn=_quantized_linear_filter,
        )

        state_dict = torch.load(
            os.path.join(checkpoint_dir, "state_dict.pt"), map_location=self.device, weights_only=False
        )
        # assign=True attaches these tensors directly (required for a meta-device skeleton --
        # there's no existing real storage to copy into) rather than copying values into the
        # skeleton's placeholder tensors.
        missing, unexpected = model.load_state_dict(state_dict, strict=True, assign=True)
        del state_dict
        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint reload mismatch: {len(missing)} missing, {len(unexpected)} unexpected keys"
            )
        model = model.to(self.device)
        model.eval()

        # Not a parameter or buffer, so load_state_dict() never touches it -- but generate()
        # depends on it (do_sample, eos/decoder_start tokens). See module docstring incident #1.
        model.generation_config = GenerationConfig.from_pretrained(checkpoint_dir)

        self.model = model
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        self.description_tokenizer = AutoTokenizer.from_pretrained(
            os.path.join(checkpoint_dir, "description_tokenizer")
        )
        torch.cuda.empty_cache()

    def unload(self):
        """Free the model and tokenizers from memory. No-op if not loaded."""
        if not self.is_loaded:
            return
        del self.model
        self.model = None
        self.tokenizer = None
        self.description_tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def vram_allocated_gb(self):
        if not torch.cuda.is_available():
            return None
        return torch.cuda.memory_allocated(self.device) / 1e9

    def __enter__(self):
        self.load()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.unload()
