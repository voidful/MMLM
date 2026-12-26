"""Conversation training with a standard-library-only manifest check."""
import argparse
import logging
import os
from pathlib import Path

from mmlm.conversation import MAX_LENGTH, read_manifest, write_example


def parse_options():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--example", type=Path, help="create a synthetic example in a new directory and exit")
    mode.add_argument("--manifest", type=Path, help="local conversation JSONL instead of voidful/mmlm_test")
    parser.add_argument("--check", action="store_true", help="validate --manifest without model loading or training")
    args = parser.parse_args()
    if args.check and args.manifest is None:
        parser.error("--check requires --manifest FILE")
    try:
        if args.example is not None:
            filename = write_example(args.example)
            print(f"Wrote {filename} (synthetic shapes and silence only).")
            parser.exit()
        if args.check:
            count = sum(1 for _ in read_manifest(args.manifest))
            print(f"Validated {count} conversation(s). No model loaded or training started.")
            parser.exit()
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return args


# Exit from help and data-only commands before importing the training stack.
if __name__ == "__main__":
    options = parse_options()

import numpy as np
import torch
from torch.utils.data import Dataset
from mmlm.utility import load_audio_to_tensor

# ========================
# Global Configuration
# ========================
WANDB_PROJECT_NAME = "mmlm-conv"
WANDB_API_KEY = os.environ.get("WANDB_API_KEY")
DATASET_NAME = "voidful/mmlm_test"
LM_MODEL_NAME = "voidful/SmolLM2-360M-Instruct-Whisper"
OUTPUT_DIR = "./mmlm-conv-training"
MODEL_SAVE_PATH = "./mmlm-conv-model"
TRAIN_TEST_SPLIT_RATIO = 0.1
EPOCHS = 500
BATCH_SIZE = 1
LEARNING_RATE = 1e-3
GRADIENT_ACCUMULATION_STEPS = 50
USE_BF16 = True
USE_FP16 = False
LOGGING_STEPS = 1
SAVE_TOTAL_LIMIT = 3
GRADIENT_CHECKPOINTING = True
PAD_VALUE = 0.0

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def initialize_wandb():
    """Initialize Weights and Biases for tracking experiments."""
    import wandb
    wandb.login(key=WANDB_API_KEY)
    wandb.init(
        project=WANDB_PROJECT_NAME,
        config={
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
        }
    )


class CustomDataset(Dataset):
    """Custom dataset class for handling audio-text data."""

    def __init__(self, data, tokenizer):
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry = self.data[idx]
        audio_path = entry["user_audio_path"]
        audio_tensor = load_audio_to_tensor(audio_path)[0]
        audio_unit = np.array(entry["machine_unit"])
        x_vector = entry["x-vector"]
        text_with_pad = entry["text_with_pad"]

        user_text_with_pad = text_with_pad[0]
        machine_text_with_pad = text_with_pad[1]

        padding_token = 0
        bos_token_id = 0
        eos_token_id = 0

        audio_unit = np.hstack((audio_unit, np.zeros((audio_unit.shape[0], 1), dtype=int)))
        for i in range(1, audio_unit.shape[0]):
            audio_unit[i, 1:] = audio_unit[i, :-1]
            audio_unit[i, 0] = padding_token

        matrix_with_bos = np.hstack((np.full((audio_unit.shape[0], 1), bos_token_id), audio_unit))
        matrix_with_bos_eos = np.hstack((matrix_with_bos, np.full((matrix_with_bos.shape[0], 1), eos_token_id)))
        input_audio_unit = matrix_with_bos_eos[:, :-1]
        target_audio_unit = matrix_with_bos_eos[:, 1:]

        return {
            "input_values": audio_tensor,
            "speaker_codecs": torch.tensor(input_audio_unit),
            "speaker_codec_labels": torch.tensor(target_audio_unit),
            "speaker_embs": torch.as_tensor(x_vector[1], dtype=torch.float32).reshape(1, -1),
            "speaker_texts": self.tokenizer(machine_text_with_pad, add_special_tokens=False, return_tensors="pt")[
                "input_ids"],
            "listener_texts": self.tokenizer(user_text_with_pad, add_special_tokens=False, return_tensors="pt")[
                "input_ids"],
        }


class CustomDataCollator:
    """Custom data collator for batching audio and text inputs."""

    def __init__(self, text_pad_value, audio_pad_value=PAD_VALUE):
        self.text_pad_value = text_pad_value
        self.audio_pad_value = audio_pad_value

    def __call__(self, batch):
        return {
            "input_values": torch.cat([item["input_values"] for item in batch]),
            "speaker_codecs": torch.cat([item["speaker_codecs"] for item in batch]),
            "speaker_codec_labels": torch.cat([item["speaker_codec_labels"] for item in batch]),
            "speaker_embs": torch.cat([item["speaker_embs"] for item in batch]),
            "speaker_texts": torch.cat([item["speaker_texts"] for item in batch]),
            "listener_texts": torch.cat([item["listener_texts"] for item in batch]),
        }


def compute_metrics(pred):
    """Compute loss as a metric."""
    pred_logits = pred.predictions
    labels = pred.label_ids
    loss_fn = torch.nn.CrossEntropyLoss()
    return {"loss": loss_fn(torch.tensor(pred_logits), torch.tensor(labels)).item()}


def within_length(row):
    # machine_unit is indexed by codec head, then by time.
    units = row["machine_unit"]
    return len(units) > 0 and 0 < len(units[0]) <= MAX_LENGTH


def main(manifest=None):
    from datasets import Dataset as HFDataset, load_dataset

    if manifest is None:
        data = load_dataset(DATASET_NAME)["train"]
    else:
        data = HFDataset.from_list(list(read_manifest(manifest)))
    logger.info(f"Loaded {len(data)} samples from dataset.")
    data = data.filter(within_length)
    if len(data) < 2:
        raise ValueError("Training needs at least two usable rows for the train/eval split. "
                         "Use --check to validate a single example.")
    logger.info(f"Filtered dataset to {len(data)} samples.")

    from transformers import Trainer, TrainingArguments
    from mmlm.model import MMLMConfig, MMLM

    use_wandb = manifest is None and int(os.environ.get("LOCAL_RANK", "0")) == 0
    if use_wandb:
        initialize_wandb()

    config = MMLMConfig(lm_model_name=LM_MODEL_NAME)
    model = MMLM(config)
    tokenizer = model.tokenizer
    logger.info("Model and tokenizer loaded.")

    # Split dataset
    data = data.train_test_split(test_size=TRAIN_TEST_SPLIT_RATIO, seed=42)
    train_dataset = CustomDataset(data['train'], tokenizer)
    eval_dataset = CustomDataset(data['test'], tokenizer)

    # Data collator
    data_collator = CustomDataCollator(tokenizer.pad_token_id)

    # Define training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        logging_strategy="steps",
        logging_steps=LOGGING_STEPS,
        save_strategy="epoch",
        save_total_limit=SAVE_TOTAL_LIMIT,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        bf16=USE_BF16,
        fp16=USE_FP16,
        report_to="wandb" if manifest is None else "none",
        run_name=f"{WANDB_PROJECT_NAME}-training",
        load_best_model_at_end=False,
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
        label_names=["listener_text_labels", "speaker_text_labels"],
        prediction_loss_only=True,
        remove_unused_columns=False,
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # Train and evaluate model
    trainer.train()
    trainer.evaluate()

    # Save model
    trainer.save_model(MODEL_SAVE_PATH)
    logger.info(f"Model and tokenizer saved to '{MODEL_SAVE_PATH}'.")

    # Finalize WandB
    if use_wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main(options.manifest)
