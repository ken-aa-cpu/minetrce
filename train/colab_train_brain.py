"""Train minetrce-brain-4b-lora (Unsloth QLoRA, 3 epochs) on Colab Pro and run sanity evals."""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

print("[1/5] Installing Unsloth and QLoRA packages...")
subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "unsloth", "trl", "datasets", "accelerate", "bitsandbytes"]
)

import unsloth
import torch
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel

MODEL_NAME = "unsloth/Qwen3.5-4B"
DATA_FILE = "/content/mc_knowledge_cot_sft.jsonl"
OUT_DIR = "/content/minetrce-brain-4b-lora"
TAR_OUT = "/content/minetrce-brain-4b-lora.tar.gz"
METRICS_OUT = "/content/brain_train_metrics.json"
SAMPLES_OUT = "/content/brain_eval_samples.json"

print(f"[2/5] Loading {MODEL_NAME} in 4-bit...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=1536,
    dtype=None,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
)

print(f"[3/5] Loading and formatting {DATA_FILE}...")
dataset = load_dataset("json", data_files=DATA_FILE, split="train")


def format_chat(example):
    text = tokenizer.apply_chat_template(
        example["messages"], tokenize=False, add_generation_prompt=False
    )
    return {"text": text}


dataset = dataset.map(format_chat)
print("Dataset rows:", len(dataset))

print("[4/5] Training 3 epochs (clean multi-epoch sweet spot)...")
t0 = time.perf_counter()
use_bf16 = torch.cuda.is_bf16_supported()
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        dataset_text_field="text",
        max_length=1536,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        num_train_epochs=3,
        learning_rate=2e-4,
        logging_steps=20,
        output_dir="/content/brain_outputs",
        bf16=use_bf16,
        fp16=not use_bf16,
        report_to="none",
    ),
)
stats = trainer.train()
elapsed = round(time.perf_counter() - t0, 2)
print("Training finished in", elapsed, "s | Metrics:", stats.metrics)

print("[5/5] Saving LoRA adapter + running 3-prompt sanity eval...")
model.save_pretrained(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)

with tarfile.open(TAR_OUT, "w:gz") as tar:
    tar.add(OUT_DIR, arcname="minetrce-brain-4b-lora")

FastLanguageModel.for_inference(model)
eval_prompts = [
    [
        {"role": "system", "content": "你是 minetrce 的版本感知 Minecraft 知識大腦（Knowledge & Commander Brain）。所有回答必須嚴格依據對應 MC 版本的真實遊戲數據，禁止幻覺。"},
        {"role": "user", "content": "為什麼 1.16.5 跟 1.21.1 挖煤炭、鐵礦、鑽石的策略完全不同？"},
    ],
    [
        {"role": "system", "content": "你是 minetrce 雙腦架構的總指揮官（Model-Sovereign Commander）。請自行判斷該採取即時反射（mode='reflex'）或深度規劃（mode='think'，先用 <think>...</think> 推演），再輸出單一 JSON GoalPacket 指令。"},
        {"role": "user", "content": "目標：繼續搭建生怪塔水渠。背景提醒(alerts)：['zombie 距離 6.2 格 (視線已被方塊阻擋/牆後)']，自身血量=100%。"},
    ],
    [
        {"role": "system", "content": "你是 minetrce 雙腦架構的總指揮官（Model-Sovereign Commander）。請自行判斷該採取即時反射（mode='reflex'）或深度規劃（mode='think'，先用 <think>...</think> 推演），再輸出單一 JSON GoalPacket 指令。"},
        {"role": "user", "content": "目標：挖煤炭。背景提醒(alerts)：['creeper 距離 3.1 格 (無遮擋威脅！)']，自身血量=85%。"},
    ],
]

samples = []
for msgs in eval_prompts:
    prompt_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text=[prompt_txt], return_tensors="pt").to("cuda")
    out_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    gen_txt = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    samples.append({"user": msgs[-1]["content"], "output": gen_txt})

Path(SAMPLES_OUT).write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
Path(METRICS_OUT).write_text(
    json.dumps(
        {
            "base_model": MODEL_NAME,
            "gpu": torch.cuda.get_device_name(0),
            "bf16": use_bf16,
            "elapsed_s": elapsed,
            "dataset_rows": len(dataset),
            "epochs": 3,
            "train_metrics": stats.metrics,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)
print("Saved", TAR_OUT, METRICS_OUT, SAMPLES_OUT)
