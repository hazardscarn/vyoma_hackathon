"""Loads/unloads the AWQ+TorchAO int4-packed indic-parler-tts checkpoint.

Checkpoint weights are hosted on Hugging Face Hub (not stored in this repo -- the raw
state_dict is ~820MB, over GitHub's 100MB file limit): hazardscarn10/indic-parler-tts-awq-int4

The checkpoint is a raw `state_dict.pt`, not a directly-loadable `from_pretrained` directory --
`model.save_pretrained()` fails on models containing TorchAO's tensor-subclass weights
(`Int4TilePackedTo4dTensor`), so it falls back to a plain `torch.save(state_dict())`. Reloading
requires the *same* two-step pattern used when the checkpoint was created and verified: first
re-create the packed tensor-subclass structure by quantizing a freshly-loaded base model with
the identical config, then `load_state_dict()` onto that structure. Loading the state dict
directly into a plain (unquantized) model fails.

See TECHNICAL_REPORT.md in this repo for the full quantization methodology and results.

**No-internet / offline deployment**: `huggingface_hub` itself isn't really avoidable here --
`transformers`/`parler_tts` depend on it internally for local cache management even when
loading purely local files -- but *network calls at runtime* are avoidable. Two ways:
1. Run once with internet available to populate the local HF cache (or pre-copy a populated
   cache / this checkpoint's files onto the target device some other way), then set the
   environment variable `HF_HUB_OFFLINE=1` before running again -- every `from_pretrained`/
   `snapshot_download` call below will then use only the local cache and never touch the
   network, raising a clear error instead of hanging if something isn't cached.
2. Pass `checkpoint_dir=` (a local directory containing state_dict.pt, the tokenizers, etc.)
   to skip the Hugging Face Hub download entirely, and pass a local directory as
   `base_model_id=` instead of the Hub repo ID -- `from_pretrained` already loads from a local
   path transparently, no code change needed for that half.
"""
import os

import torch
import torch.nn as nn
from transformers import AutoTokenizer
from parler_tts import ParlerTTSForConditionalGeneration
from torchao.quantization import quantize_, Int4WeightOnlyConfig
from huggingface_hub import snapshot_download

BASE_MODEL_ID = "ai4bharat/indic-parler-tts"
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

    def __init__(self, checkpoint_repo_id=CHECKPOINT_REPO_ID, base_model_id=BASE_MODEL_ID,
                 checkpoint_dir=None, device=None, hf_token=None, hf_cache_dir=None):
        self.checkpoint_repo_id = checkpoint_repo_id
        self.checkpoint_dir = checkpoint_dir  # local path override -- skips snapshot_download if set
        self.base_model_id = base_model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hf_token = hf_token or os.environ.get("hf_token")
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
        after the first call) unless `checkpoint_dir=` was passed to __init__, in which case
        that local directory is used directly and the Hub is never contacted for it."""
        if self.is_loaded:
            return

        checkpoint_dir = self.checkpoint_dir or snapshot_download(
            repo_id=self.checkpoint_repo_id, token=self.hf_token
        )

        model = ParlerTTSForConditionalGeneration.from_pretrained(
            self.base_model_id, token=self.hf_token, torch_dtype=torch.bfloat16
        ).to(self.device)
        quantize_(
            model,
            Int4WeightOnlyConfig(group_size=GROUP_SIZE, int4_packing_format="tile_packed_to_4d"),
            filter_fn=_quantized_linear_filter,
        )

        state_dict = torch.load(
            os.path.join(checkpoint_dir, "state_dict.pt"), map_location=self.device, weights_only=False
        )
        missing, unexpected = model.load_state_dict(state_dict, strict=True)
        del state_dict
        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint reload mismatch: {len(missing)} missing, {len(unexpected)} unexpected keys"
            )
        model.eval()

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
