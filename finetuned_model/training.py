"""QLoRA fine-tuning pipeline for Qwen2.5-1.5B-Instruct (Week 5).

This script is designed to run on a CUDA-capable GPU (e.g., Colab T4).
It will NOT work on CPU — bitsandbytes requires CUDA for 4-bit quantization.

Usage (on GPU machine):
    python -m finetuned_model.training

The trained adapter is saved to OUTPUT_DIR and can be loaded for inference
by setting ADAPTER_PATH=<OUTPUT_DIR> when running the main application.
"""

import gc
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

# Configuration
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET_NAME = "mlabonne/guanaco-llama2-1k"
OUTPUT_DIR = os.getenv("ADAPTER_OUTPUT_DIR", "./qlora-adapter")
MAX_SEQ_LEN = 512


def train() -> str:
    """Run the complete QLoRA fine-tuning pipeline.
    
    Returns the path to the saved adapter.
    """
    assert torch.cuda.is_available(), (
        "CUDA is required for QLoRA training. "
        "Run this script on a GPU machine (e.g., Colab T4)."
    )
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 1. Quantization config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # 2. Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.use_cache = False

    # 3. Format dataset
    raw_ds = load_dataset(DATASET_NAME, split="train")

    def to_chat_text(example):
        raw = example["text"]
        instruction = raw.split("[INST]")[-1].split("[/INST]")[0].strip()
        response = raw.split("[/INST]")[-1].replace("</s>", "").strip()
        messages = [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response},
        ]
        return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}

    train_ds = raw_ds.map(to_chat_text, remove_columns=raw_ds.column_names)
    print(f"Training dataset: {len(train_ds)} examples")

    # 4. Prepare model for k-bit training and attach LoRA
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 5. Configure and run training
    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        bf16=True,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
    )

    # IMPORTANT: Actually train the model (the Week 5 notebook was missing this call)
    print("Starting QLoRA training...")
    trainer.train()
    print("Training complete.")

    # 6. Save adapter
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Adapter saved to {OUTPUT_DIR}")

    # 7. Cleanup
    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()

    return OUTPUT_DIR


if __name__ == "__main__":
    train()
