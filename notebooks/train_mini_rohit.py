"""
End-to-End Fine-Tuning & Quantization Pipeline for 'Mini Rohit' (SmolLM2-135M-Instruct).
Uses assistant-only cross-entropy loss masking so 100% of gradient updates optimize
grounded [CONTEXT] -> [ANSWER] generation without leaking system prompt tokens.
"""

import os
import shutil
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, PeftModel
from trl import SFTTrainer, SFTConfig

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
OUTPUT_DIR = "./mini-rohit-lora"
MERGED_DIR = "./mini-rohit-merged"
ONNX_DIR = "./mini-rohit-onnx-q8"


def get_dir_size_mb(path: str) -> float:
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return round(total / (1024 * 1024), 2)


def main():
    print(f"Using device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # 1. Load Tokenizer & Base Model in FP16 (T4 compute 7.5 safe)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        device_map="auto",
    )

    # 2. Load JSONL Datasets (keep 'messages' column so TRL applies assistant_only_loss cleanly)
    dataset = load_dataset(
        "json",
        data_files={"train": "data/train.jsonl", "validation": "data/val.jsonl"},
    )
    print("Sample training message pair:\n", dataset["train"][0]["messages"][1]["content"][:280], "...\n")

    # 3. Configure LoRA across attention + MLP layers
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    # 4. SFT Config with assistant_only_loss=True (trains strictly on assistant replies)
    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        max_length=512,
        num_train_epochs=8,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.08,
        assistant_only_loss=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        bf16=False,
        fp16=True,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=peft_config,
        processing_class=tokenizer,
        args=sft_config,
    )

    print("Starting assistant-only LoRA SFT training...")
    trainer.train()

    eval_metrics = trainer.evaluate()
    print(f"Final Validation Loss: {eval_metrics['eval_loss']:.4f}")

    # 5. Merge LoRA Adapter into Base Model
    trainer.model.save_pretrained(OUTPUT_DIR)
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float16)
    merged_model = PeftModel.from_pretrained(base_model, OUTPUT_DIR)
    merged_model = merged_model.merge_and_unload()

    merged_model.save_pretrained(MERGED_DIR)
    tokenizer.save_pretrained(MERGED_DIR)
    print(f"Merged FP16 model saved ({get_dir_size_mb(MERGED_DIR)} MB)")

    # 6. Export to Quantized ONNX (<110 MB)
    try:
        from optimum.onnxruntime import ORTModelForCausalLM, ORTQuantizer
        from optimum.onnxruntime.configuration import AutoQuantizationConfig

        print("Exporting to ONNX and applying INT8 quantization...")
        ort_model = ORTModelForCausalLM.from_pretrained(MERGED_DIR, export=True)
        raw_onnx = "./mini-rohit-onnx-fp32"
        ort_model.save_pretrained(raw_onnx)
        tokenizer.save_pretrained(raw_onnx)

        quantizer = ORTQuantizer.from_pretrained(raw_onnx)
        qconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=True)
        quantizer.quantize(save_dir=ONNX_DIR, quantization_config=qconfig)
        tokenizer.save_pretrained(ONNX_DIR)
        shutil.rmtree(raw_onnx, ignore_errors=True)

        print(f"SUCCESS! Quantized ONNX model size: {get_dir_size_mb(ONNX_DIR)} MB (target < 200 MB)")
    except Exception as e:
        print(f"ONNX export skipped ({e}). Use llama.cpp GGUF quantization cell for <100 MB export.")


if __name__ == "__main__":
    main()