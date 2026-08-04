"""Minimal usage example / smoke test for the QuantizedIndicConformer inference module.

By default this downloads the quantized checkpoint from Hugging Face Hub on first run
(cached locally after that -- see model_loader.py's module docstring) and the base
model's tiny model_onnx.py glue code from ai4bharat/indic-conformer-600m-multilingual.
No token needed if the checkpoint repo is public.

To load from a directory you've already downloaded yourself instead (e.g. for a
one-time-download-then-fully-local deployment on a device like Jetson Orin), pass
checkpoint_dir= explicitly:
    engine = QuantizedIndicConformer(checkpoint_dir="/path/to/downloaded/checkpoint")

Run from the project root with the project's venv active:
    python3 -m asr_exports.example_usage
"""
from asr_exports import QuantizedIndicConformer, ASRTranscriber

if __name__ == "__main__":
    engine = QuantizedIndicConformer()
    print("Loading model...")
    engine.load()
    print(f"Loaded. {engine.resource_usage()}")

    asr = ASRTranscriber(engine)

    # Point these at any local Hindi/Tamil audio you have -- this example uses paths
    # that assume you're running from this project's own eval_data (adjust for your
    # own audio otherwise).
    import sys
    from pathlib import Path
    audio_path = sys.argv[1] if len(sys.argv) > 1 else "eval_data/audio/Hindi_eval_0.wav"
    language = sys.argv[2] if len(sys.argv) > 2 else "Hindi"

    if Path(audio_path).exists():
        text_ctc = asr.transcribe_file(audio_path, language=language, decoding="ctc")
        print(f"[{language}, ctc]  {text_ctc}")
        text_rnnt = asr.transcribe_file(audio_path, language=language, decoding="rnnt")
        print(f"[{language}, rnnt] {text_rnnt}")
    else:
        print(f"({audio_path} not found -- pass a real audio path as the first argument)")

    engine.unload()
    print("Unloaded.")
