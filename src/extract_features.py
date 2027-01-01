"""Extract stimulus embeddings from raw-data/ and save them as JSON.

    python src/extract_features.py                    # face and music
    python src/extract_features.py --domain speech    # IEMOCAP (Appendix G)

Output: data/<domain>/features.json, {"meta": ..., "features": {stimulus id: [float, ...]}}.
Run create_dataset.py first: the stimulus ids are those of REA.json.

face  : penultimate layer of MT-EmotiEffNet (HSEmotion, enet_b0_8_va_mtl), 1,280 dims, on the whole image.
music : MERT-v1-330M, penultimate transformer layer averaged over time, 1,024 dims.
speech: WavLM-Large, processed in the same way as music, 1,024 dims.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import data_io

FACE_MODEL = "enet_b0_8_va_mtl"
MUSIC_MODEL = "m-a-p/MERT-v1-330M"
MUSIC_REVISION = "5240c2708a5acaee1007f43fb9735c7dcd0b78c9"
SPEECH_MODEL = "microsoft/wavlm-large"
SPEECH_REVISION = "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"


def extract_face(paths, device):
    from hsemotion.facial_emotions import HSEmotionRecognizer
    from PIL import Image

    model = HSEmotionRecognizer(model_name=FACE_MODEL, device=device)
    for path in paths:
        yield model.extract_features(np.array(Image.open(path).convert("RGB")))


def extract_audio(paths, device, name, revision):
    """Penultimate hidden layer averaged over time, for MERT (music) and WavLM (speech)."""
    import librosa
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    processor = Wav2Vec2FeatureExtractor.from_pretrained(name, revision=revision)
    # MERT runs the model code of its Hugging Face repository; WavLM is part of transformers.
    model = AutoModel.from_pretrained(name, revision=revision, trust_remote_code=name == MUSIC_MODEL)
    model = model.to(device).eval()
    for path in paths:
        audio, _ = librosa.load(path, sr=processor.sampling_rate, mono=True)
        inputs = processor(audio, sampling_rate=processor.sampling_rate, return_tensors="pt")
        with torch.inference_mode():
            out = model(**inputs.to(device), output_hidden_states=True)
        yield out.hidden_states[-2][0].mean(dim=0).float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", nargs="+", choices=["face", "music", "speech"], default=["face", "music"])
    parser.add_argument("--raw-dir", type=Path, default=data_io.ROOT / "raw-data")
    parser.add_argument("--data-dir", type=Path, default=data_io.DATA_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    for domain in args.domain:
        stimuli = data_io.read_json(args.data_dir / domain / "REA.json")["meta"]["stimuli"]
        # IEMOCAP paths are relative to the release folder (raw-data/speech)
        folder = args.raw_dir / domain / ("" if domain == "speech" else "stimuli")
        paths = [folder / name for name in stimuli.values()]
        if domain == "face":
            vectors, meta = extract_face(paths, args.device), {"model": FACE_MODEL}
        elif domain == "music":
            vectors = extract_audio(paths, args.device, MUSIC_MODEL, MUSIC_REVISION)
            meta = {"model": MUSIC_MODEL, "revision": MUSIC_REVISION, "layer": -2}
        else:
            vectors = extract_audio(paths, args.device, SPEECH_MODEL, SPEECH_REVISION)
            meta = {"model": SPEECH_MODEL, "revision": SPEECH_REVISION, "layer": -2}

        features = {}
        for i, (stim, vector) in enumerate(zip(stimuli, vectors), 1):
            vector = np.asarray(vector, dtype=np.float32).ravel()
            if not np.isfinite(vector).all():
                raise ValueError(f"non-finite feature for {stimuli[stim]}")
            features[stim] = [float(f"{v:.7g}") for v in vector]
            if i % 100 == 0 or i == len(stimuli):
                print(f"[{domain}] {i}/{len(stimuli)}", flush=True)
        dims = {len(v) for v in features.values()}
        assert len(dims) == 1 and features.keys() == stimuli.keys()

        path = args.data_dir / domain / "features.json"
        data_io.write_json(path, {"meta": {**meta, "dim": dims.pop()}, "features": features})
        print(f"[{domain}] wrote {path}")


if __name__ == "__main__":
    main()
