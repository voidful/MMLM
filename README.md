# MMLM (Multi-Modality Learning Model)

MMLM is an experimental speech and text model. The conversation trainer
pairs a listener's audio and aligned text with the machine's aligned reply,
codec IDs and speaker embedding. The earlier `<audio>` and `<image>`
notation was a sketch. The conversation loader has no image input or
inline tag parser. To avoid silently dropping an image, the manifest check
rejects non-empty `image`, `images`, `image_path`, `image_paths` and
`image_url` fields with the line number. Empty placeholders such as
`"images": []` and metadata such as `"id": "42"` are allowed.

[Python package](setup.py) · [Dependencies](requirements.txt) · [Tests](tests)

## Try one conversation locally

From a checkout, choose a new directory. These two commands need only Python
and make no network requests.

```sh
python train_conv.py --example "my sample"
python train_conv.py --manifest "my sample/conversation.jsonl" --check
```

Expect `Validated 1 conversation(s). No model loaded or training started.`
Open the generated JSONL to see a complete record. Its text pair is
`["Hello!", "Hi there!"]` in **user, machine** order. Its audio is one second
of silence and its codec IDs and embeddings are zeros. Use these placeholders
to test shapes only. The script refuses to replace an existing example
directory.

## Use your data

Save one UTF-8 JSON object per line. The local loader uses the default
[model dimensions](mmlm/conversation.py).

| Field | What to supply |
| --- | --- |
| `user_audio_path` | Path to a PCM WAV, absolute or relative to the JSONL file. The trainer converts it to mono at 24 kHz. |
| `text_with_pad` | Two nonempty strings. The user's aligned words come first and the machine's aligned reply comes second. Preserve alignment padding. |
| `machine_unit` | Encoded **reply** audio. Supply eight equally long lists of integer IDs from 0 through 2047, one list per codebook. Each list has 1 to 8192 frames. |
| `x-vector` | A pair in the same role order. The user slot may be `null`. Supply the reply speaker's 192 finite numbers at index 1, as a flat list or a single row. |

Replace all placeholders with matching, authorized data. A WAV and transcript
alone cannot supply the reply codes or speaker features. Run `--check` again.
An invalid record reports its file, line and field. The check validates
structure and audio readability. It cannot verify that words match the
recording or that the embeddings came from the intended speaker.

## Training boundary

Removing `--check` starts the training path. It needs at least two usable
records for a train/evaluation split. Local manifests disable W&B reporting.
Running `python train_conv.py` without a manifest uses the original
`voidful/mmlm_test` dataset and W&B integration. Review the training constants
and output directories in [train_conv.py](train_conv.py) first.

Training requires a compatible GPU environment including PyTorch, NumPy,
pydub, Hugging Face Datasets and Transformers, Liger Kernel and FlashAttention 2.
The default path also uses W&B. The model loader fetches external checkpoints
and enables remote model code. Review the sources before training.
The input check does not test this environment or run inference.

Run the offline input tests with `python -S -m unittest discover -s tests`.
