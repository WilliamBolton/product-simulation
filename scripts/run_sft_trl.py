#!/usr/bin/env python3
"""SFT training using transformers + trl + peft (fallback, portable).

Works on Linux/CUDA and any platform with transformers support.

Prerequisites:
    uv pip install 'productsim[sft-trl]'
    # OR: pip install transformers trl peft bitsandbytes

Usage:
    uv run python scripts/run_sft_trl.py
    uv run python scripts/run_sft_trl.py --model meta-llama/Llama-3.2-1B-Instruct --epochs 3
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("sft_trl")


def main(
    model_name: str = "meta-llama/Llama-3.2-1B-Instruct",
    data_dir: str = "data/sft",
    output_dir: str = "data/models/sft_adapter_trl",
    epochs: int = 3,
    batch_size: int = 4,
    lr: float = 1e-5,
    max_seq_len: int = 2048,
    lora_r: int = 16,
    lora_alpha: int = 32,
) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    logger.info(f"Loading model: {model_name}")

    # Quantization config (4-bit for memory efficiency)
    bnb_config = None
    if torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto" if torch.cuda.is_available() else None,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )

    # LoRA configuration
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # Load data
    data_path = Path(data_dir)
    dataset = load_dataset("json", data_files={
        "train": str(data_path / "train.jsonl"),
        "validation": str(data_path / "val.jsonl"),
    })

    # Format for chat
    def format_chat(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}

    dataset = dataset.map(format_chat)

    # Training config
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        max_seq_length=max_seq_len,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=100,
        save_steps=200,
        warmup_ratio=0.1,
        bf16=torch.cuda.is_available(),
        gradient_accumulation_steps=4,
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        tokenizer=tokenizer,
    )

    logger.info("Starting training...")
    trainer.train()

    # Save
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"Model saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SFT training with TRL")
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--data", default="data/sft")
    parser.add_argument("--output", default="data/models/sft_adapter_trl")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()

    main(
        model_name=args.model, data_dir=args.data, output_dir=args.output,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
    )
