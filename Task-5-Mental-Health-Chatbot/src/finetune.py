"""
finetune.py

Fine-tunes DistilGPT2 on the EmpatheticDialogues-format dataset using
Hugging Face's Trainer API, so the model learns to generate gentle,
emotionally supportive responses to a described situation.

This module requires `torch` and a real installation of `transformers`
and `datasets` (see requirements.txt). It is written to run on CPU (slow
but functional) or GPU (recommended). In network- or compute-restricted
environments (e.g. this project's CI sandbox) actually running this
script may not be feasible — in that case, use the lightweight
RetrievalDemoBackend in chatbot.py instead, which requires no GPU and no
extra downloads, and mirrors the same seed dataset.

Usage:
    python -m src.finetune --epochs 3 --output_dir models/distilgpt2-empathetic

Author: DevelopersHub AI/ML Engineering Internship - Task 5
"""

import argparse
import os

import pandas as pd


def format_training_example(situation: str, response: str) -> str:
    """
    Format a single training example as a prompt/response pair for
    causal language modeling. DistilGPT2 is a decoder-only model, so we
    train it to continue "Situation: ... \n Supportive response: ..."
    with the empathetic reply, using an explicit end-of-text marker so
    generation can be stopped cleanly at inference time.
    """
    return f"Situation: {situation}\nSupportive response: {response}<|endoftext|>"


def build_finetuning_dataset(df: pd.DataFrame):
    """
    Convert the (emotion, situation, response) dataframe into a Hugging
    Face `datasets.Dataset` of formatted text examples ready for
    tokenization.
    """
    from datasets import Dataset

    texts = [
        format_training_example(row.situation, row.response)
        for row in df.itertuples()
    ]
    return Dataset.from_dict({"text": texts})


def tokenize_dataset(dataset, tokenizer, max_length: int = 128):
    """Tokenize the text dataset for causal LM training."""
    def _tokenize(batch):
        encodings = tokenizer(
            batch["text"], truncation=True, max_length=max_length, padding="max_length",
        )
        encodings["labels"] = encodings["input_ids"].copy()
        return encodings

    return dataset.map(_tokenize, batched=True, remove_columns=["text"])


def run_finetuning(
    train_df: pd.DataFrame,
    output_dir: str = "models/distilgpt2-empathetic",
    base_model: str = "distilgpt2",
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 5e-5,
) -> None:
    """
    Fine-tune DistilGPT2 on the empathetic-dialogue dataset using the
    Hugging Face Trainer API, and save the resulting model + tokenizer
    to `output_dir` so it can be loaded later by
    chatbot.FineTunedBackend.

    Parameters
    ----------
    train_df : pd.DataFrame
        Dataframe with columns [emotion, situation, response].
    output_dir : str
        Directory to save the fine-tuned model and tokenizer.
    base_model : str
        Hugging Face model id of the base model to fine-tune.
    epochs : int
        Number of training epochs.
    batch_size : int
        Per-device training batch size.
    learning_rate : float
        AdamW learning rate.
    """
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer,
        DataCollatorForLanguageModeling, Trainer, TrainingArguments,
    )

    print(f"Loading base model and tokenizer: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.eos_token  # GPT-2 has no pad token by default
    model = AutoModelForCausalLM.from_pretrained(base_model)

    print("Building and tokenizing the training dataset...")
    dataset = build_finetuning_dataset(train_df)
    tokenized_dataset = tokenize_dataset(dataset, tokenizer)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        logging_steps=25,
        save_strategy="epoch",
        save_total_limit=1,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    print(f"Starting fine-tuning for {epochs} epoch(s)...")
    trainer.train()

    print(f"Saving fine-tuned model to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Fine-tuning complete.")


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune DistilGPT2 on empathetic dialogues")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--output_dir", type=str, default="models/distilgpt2-empathetic")
    parser.add_argument("--base_model", type=str, default="distilgpt2")
    return parser.parse_args()


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data import fetch_or_generate_dataset, save_dataset_locally

    args = parse_args()
    df, is_synthetic = fetch_or_generate_dataset()
    save_dataset_locally(df)
    run_finetuning(
        df,
        output_dir=args.output_dir,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
