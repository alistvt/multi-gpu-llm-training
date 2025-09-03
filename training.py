#!/usr/bin/env python
import os, random, torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

def build_tiny_dataset(n=200):
    # A super small corpus, repeated a bit to get a few steps in quickly.
    seeds = [
        "Large language models memorize some facts about people.",
        "Privacy audits try to detect memorized training examples.",
        "Membership inference attacks test if a sample influenced training.",
        "RAG systems retrieve documents to ground model responses.",
        "Differential privacy can reduce verbatim recall at a utility cost.",
        "Gradient checkpointing saves memory at the expense of speed.",
        "Tokenization choices affect both privacy and performance.",
        "Multilingual models may memorize differently across languages.",
        "Loss spikes can correlate with example-level memorization.",
        "We test whether multi-GPU DDP is actually running."
    ]
    texts = [random.choice(seeds) for _ in range(n)]
    return Dataset.from_dict({"text": texts})

def main():
    model_name = os.environ.get("PYTHIA_NAME", "EleutherAI/pythia-6.9b-deduped")
    outdir = os.environ.get("OUT_DIR", "./out-pythia6.9b-ddp")
    max_steps = int(os.environ.get("MAX_STEPS", "40"))  # short & sweet
    per_device_bs = int(os.environ.get("BATCH_SIZE", "1"))
    grad_accum = int(os.environ.get("GRAD_ACCUM", "4"))
    block_size = int(os.environ.get("BLOCK_SIZE", "256"))

    # Helpful logging to confirm DDP usage
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    print(f"[Rank {local_rank}] Starting. WORLD_SIZE={world_size}")

    # Load tokenizer & model (full finetune)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # bfloat16 is ideal on H100; fall back if not available
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=None,            # important: let DDP handle device placement
        attn_implementation="eager" # keep it simple/compatible
    )
    model.gradient_checkpointing_enable()

    # Tiny dataset
    ds = build_tiny_dataset(n=200)

    def tokenize(example):
        return tokenizer(
            example["text"],
            truncation=True,
            max_length=block_size,
            padding="max_length",
        )

    tokenized = ds.map(tokenize, batched=True, remove_columns=["text"])

    # Causal LM collator (no MLM)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Training args (short run, logs show DDP world size)
    args = TrainingArguments(
        output_dir=outdir,
        overwrite_output_dir=True,
        do_train=True,
        do_eval=False,
        max_steps=max_steps,                   # finish fast
        per_device_train_batch_size=per_device_bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=2e-5,
        warmup_steps=0,
        weight_decay=0.0,
        logging_steps=5,
        save_steps=0,
        bf16=(torch_dtype == torch.bfloat16),
        fp16=(torch_dtype == torch.float16),
        dataloader_num_workers=2,
        report_to=[],                          # no wandb by default
        ddp_find_unused_parameters=False,      # cleaner DDP
    )

    # Print a line from each rank so you can see both ranks logging
    print(f"[Rank {local_rank}] Trainer init. Using dtype={torch_dtype}, bs/device={per_device_bs}, "
          f"grad_accum={grad_accum}, max_steps={max_steps}")

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        tokenizer=tokenizer,
        data_collator=collator,
    )

    trainer.train()
    # Confirm each rank reached the end
    print(f"[Rank {local_rank}] Training complete.")

if __name__ == "__main__":
    main()
