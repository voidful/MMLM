"""Offline input contract for the default MMLM conversation configuration."""
import json
import math
from pathlib import Path
import wave


NUM_HEADS = 8
CODEBOOK_SIZE = 2048
SPEAKER_DIM = 192
MAX_LENGTH = 8192


def _vector(value, index):
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list) or len(value) != SPEAKER_DIM:
        raise ValueError(f"x-vector[{index}] must have {SPEAKER_DIM} values")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in value):
        raise ValueError(f"x-vector[{index}] must contain finite numbers")
    return value


def validate_record(row, directory):
    """Validate a local row and resolve paths relative to its JSONL file."""
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    for field in ("image", "images", "image_path", "image_paths", "image_url"):
        if row.get(field) not in (None, "", []):
            raise ValueError(f"{field}: image input is not supported by the conversation trainer")
    texts = row.get("text_with_pad")
    if not isinstance(texts, list) or len(texts) != 2 or not all(
        isinstance(text, str) and text.strip() for text in texts
    ):
        raise ValueError("text_with_pad must be [user text, machine text]")

    units = row.get("machine_unit")
    if not isinstance(units, list) or len(units) != NUM_HEADS:
        raise ValueError(f"machine_unit must have {NUM_HEADS} codebooks")
    for i, codes in enumerate(units):
        if not isinstance(codes, list) or not codes or len(codes) != len(units[0]):
            raise ValueError(f"machine_unit[{i}] must have the same nonzero length as the first row")
        if not all(type(code) is int and 0 <= code < CODEBOOK_SIZE for code in codes):
            raise ValueError(f"machine_unit[{i}] expects integer IDs in [0, {CODEBOOK_SIZE})")

    vectors = row.get("x-vector")
    if not isinstance(vectors, list) or len(vectors) != 2:
        raise ValueError("x-vector must be a pair with the speaker embedding at index 1")
    if len(units[0]) > MAX_LENGTH:
        raise ValueError(f"machine_unit exceeds {MAX_LENGTH} frames")
    listener = None if vectors[0] is None else [_vector(vectors[0], 0)]
    speaker = _vector(vectors[1], 1)

    name = row.get("user_audio_path")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("missing user_audio_path")
    path = (directory / name).resolve()
    try:
        with wave.open(str(path), "rb") as wav:
            frames = wav.getnframes()
            if not frames or not wav.getframerate():
                raise ValueError("empty user_audio_path WAV")
            wav.setpos(frames - 1)
            if len(wav.readframes(1)) != wav.getnchannels() * wav.getsampwidth():
                raise ValueError("truncated user_audio_path WAV")
    except (OSError, EOFError, wave.Error) as exc:
        raise ValueError(f"user_audio_path must point to a readable PCM WAV: {path}") from exc
    return {**row, "user_audio_path": str(path), "x-vector": [listener, [speaker]]}


def read_manifest(filename):
    """Yield validated rows, reporting their original line numbers."""
    path = Path(filename)
    count = 0
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = validate_record(json.loads(line), path.parent)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            count += 1
            yield row
    if not count:
        raise ValueError(f"{path}: empty manifest")


def write_example(directory):
    """Write a shape-only example without downloading or recording any audio."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    with wave.open(str(directory / "user.wav"), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "NONE"))
        wav.writeframes(bytes(24000 * 2))
    record = {
        "user_audio_path": "user.wav",
        "text_with_pad": ["Hello!", "Hi there!"],
        "machine_unit": [[0] * 12 for _ in range(NUM_HEADS)],
        "x-vector": [[[0.0] * SPEAKER_DIM], [[0.0] * SPEAKER_DIM]],
    }
    manifest = directory / "conversation.jsonl"
    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return manifest
