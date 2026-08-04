"""Loads/unloads the INT8-quantized indic-conformer-600m-multilingual checkpoint.

The checkpoint is an ONNX+TorchScript bundle (encoder.onnx quantized to INT8 via
onnxruntime.quantization.quantize_dynamic; ctc_decoder/rnnt_decoder/joint network/
per-language heads unchanged fp32 -- see quantization_plan/02-onnx-dynamic-int8.md),
not a `transformers`-native architecture -- it's served through onnxruntime
InferenceSessions plus a TorchScript preprocessor, wired together by a small custom
class (`IndicASRModel`, `model_onnx.py`) that the base model's own HF repo publishes.

**Why this doesn't use `AutoModel.from_pretrained(..., trust_remote_code=True)`:**
that classmethod is overridden by the base model's own code to always call
`huggingface_hub.snapshot_download(repo_id=pretrained_model_name_or_path)` --
it can't be pointed at an arbitrary local directory, only a real HF repo id. Since
`IndicASRModel.__init__` only ever reads from `{config.ts_folder}/assets/...` (no
other `from_pretrained` machinery), this module imports the vendored `_model_onnx.py`
(see that file's header for why it's vendored rather than fetched live -- the base
repo is gated) and constructs `IndicASRConfig(ts_folder=<local checkpoint dir>)`
directly, bypassing `snapshot_download` for the checkpoint's own weights entirely.

**One-time download, then fully local** (matters for a device like Jetson Orin doing
repeated dynamic load/unload -- see the module-level LOAD/UNLOAD note below): the
quantized weights (`repo_id`, default `hazardscarn10/indic-conformer-600m-int8`,
public, no token needed) are cached locally by `huggingface_hub` on first use. Every
`load()` after that reads only from the local HF cache -- pass `checkpoint_dir=` to
skip the Hub lookup entirely once you've copied a checkpoint onto a target device by
some other means (see README's offline section).
"""
import gc
import importlib.util
from pathlib import Path

import psutil
import torch

DEFAULT_REPO_ID = "hazardscarn10/indic-conformer-600m-int8"
_VENDORED_CODE_PATH = Path(__file__).parent / "_model_onnx.py"


def _resolve_checkpoint_dir(checkpoint_dir, repo_id, token=None):
    if checkpoint_dir is not None:
        return Path(checkpoint_dir)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=repo_id, token=token))


class QuantizedIndicConformer:
    """Owns the loaded ASR model and its memory.

    Usage:
        engine = QuantizedIndicConformer()
        engine.load()
        ...
        engine.unload()

    Or as a context manager:
        with QuantizedIndicConformer() as engine:
            ...

    Pass checkpoint_dir="/local/path" to load from a directory you've already
    downloaded (e.g. onto a Jetson via `huggingface-cli download` once, ahead of
    time) instead of resolving through the Hugging Face Hub every time.
    """

    def __init__(self, checkpoint_dir=None, repo_id=DEFAULT_REPO_ID, token=None):
        self.checkpoint_dir_arg = checkpoint_dir
        self.repo_id = repo_id
        self.token = token
        self.model = None

    @property
    def is_loaded(self):
        return self.model is not None

    def load(self):
        """Resolve the checkpoint (local path or HF Hub, cached after first call)
        and construct IndicASRModel directly against it. No-op if already loaded."""
        if self.is_loaded:
            return

        model_dir = _resolve_checkpoint_dir(self.checkpoint_dir_arg, self.repo_id, self.token)

        spec = importlib.util.spec_from_file_location("indic_asr_model_onnx", _VENDORED_CODE_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # NB on IndicASRConfig(SOS=...): the base repo's config.json states SOS=256,
        # but IndicASRConfig's own class default is SOS=5632 and neither
        # AutoModel.from_pretrained's overridden classmethod nor this loader ever
        # reads config.json to override it -- both paths end up using the class
        # default. This was tested empirically, not assumed: RNNT decoding under the
        # 5632 default produced correct, sensible transcriptions across the full
        # eval set (see quantization_plan/00-baseline.md, 02-onnx-dynamic-int8.md --
        # RNNT WER was consistently as good as or better than CTC). Not overriding
        # it here, to stay exactly consistent with what was actually validated.
        config = module.IndicASRConfig(ts_folder=str(model_dir))
        self.model = module.IndicASRModel(config)

    def unload(self):
        """Free the model (and its ~29 ONNX Runtime sessions) from memory. No-op if
        not loaded. There's no explicit ONNX Runtime session.close() -- dropping the
        last reference and forcing a gc pass is the standard way to release them."""
        if not self.is_loaded:
            return
        del self.model
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def resource_usage(self):
        """Process RSS -- the trustworthy cross-platform memory number for this
        model (ONNX Runtime allocates through its own arena, invisible to
        torch.cuda.* even when CUDA is available -- see quantization_plan/eval-metrics.md).
        cuda_allocated_gb is populated only when CUDA is actually in use."""
        usage = {"rss_gb": psutil.Process().memory_info().rss / 1e9, "cuda_allocated_gb": None}
        if torch.cuda.is_available():
            usage["cuda_allocated_gb"] = torch.cuda.memory_allocated() / 1e9
        return usage

    def __enter__(self):
        self.load()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.unload()
