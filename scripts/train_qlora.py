#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""QLoRA SFT for one FURINA agent (A1/A2/A3/A4/A5)."""
import os, json, argparse, gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from datasets import Dataset

MODEL = "/root/autodl-tmp/models/Qwen3.8-27B"
OUT_BASE = "/root/autodl-tmp/adapters"


def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def to_prompt_completion(example):
    if example.get("messages"):
        msgs = example["messages"]
        return {"prompt": msgs[:-1], "completion": [msgs[-1]]}
    # A5 schema: {QuestionId, system, user, target}
    return {
        "prompt": [
            {"role": "system", "content": example["system"]},
            {"role": "user", "content": example["user"]},
        ],
        "completion": [{"role": "assistant", "content": example["target"]}],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=["A1", "A2", "A3", "A4", "A5"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--max_samples", type=int, default=0, help="sanity check: limit train samples")
    ap.add_argument("--data_dir", type=str, default="/root/autodl-tmp/sft_data",
                    help="directory containing {agent}_train.jsonl and {agent}_val.jsonl")
    ap.add_argument("--tag", type=str, default="",
                    help="optional tag for output dir, e.g. 't3' -> A1_t3_seed42")
    ap.add_argument("--init_adapter", type=str, default="",
                    help="path to an existing adapter to CONTINUE training from (e.g. 1ep checkpoint)")
    ap.add_argument("--base_model", type=str, default=MODEL,
                    help="底座模型路径（默认 27B；第二底座泛化实验传 Qwen3-14B）")
    args = ap.parse_args()

    tag_part = f"{args.tag}_" if args.tag else ""
    out_dir = os.path.join(OUT_BASE, f"{args.agent}_{tag_part}seed{args.seed}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[train] agent={args.agent} seed={args.seed} epochs={args.epochs} "
          f"lr={args.lr} max_len={args.max_length} max_samples={args.max_samples} "
          f"data_dir={args.data_dir} tag={args.tag!r} out={out_dir} "
          f"init_adapter={args.init_adapter!r}", flush=True)

    gc.collect()
    torch.cuda.empty_cache()

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # 超长样本从左侧截断：砍 prompt 开头，完整保留尾部 completion
    tokenizer.truncation_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    # 手动替代 prepare_model_for_kbit_training：只将 norm 层转 fp32，
    # 避免 embed/lm_head cast 到 fp32 导致 +4.7GB OOM
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    for name, param in model.named_parameters():
        if "norm" in name.lower():
            param.data = param.data.to(torch.float32)
    model.config.use_cache = False

    if args.init_adapter:
        # 续训模式：加载已有 adapter 权重，继续训练（LR 调度按本次 epochs 重新开始）
        print(f"[train] resuming from existing adapter: {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        lora = LoraConfig(
            r=32,
            lora_alpha=64,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_raw = load_jsonl(os.path.join(args.data_dir, f"{args.agent}_train.jsonl"))
    val_raw = load_jsonl(os.path.join(args.data_dir, f"{args.agent}_val.jsonl"))
    if args.max_samples:
        train_raw = train_raw[:args.max_samples]
    print(f"[train] train={len(train_raw)} val={len(val_raw)}", flush=True)

    train_ds = Dataset.from_list(train_raw)
    train_ds = train_ds.map(to_prompt_completion, remove_columns=train_ds.column_names)
    val_ds = Dataset.from_list(val_raw)
    val_ds = val_ds.map(to_prompt_completion, remove_columns=val_ds.column_names)

    eff_bs = 4
    steps_per_epoch = max(len(train_raw) // eff_bs, 1)
    save_steps = 500
    warmup_steps = max(int(steps_per_epoch * args.epochs * 0.03), 3)

    cfg = SFTConfig(
        output_dir=out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=eff_bs,
        learning_rate=args.lr,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        logging_steps=20,
        # 训练期不做中途评估：eval 前向叠加训练状态会显存峰值 OOM；
        # 评估在训练结束后用独立脚本运行
        eval_strategy="no",
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=3,
        bf16=True,
        seed=args.seed,
        report_to="none",
        gradient_checkpointing=True,
        max_length=args.max_length,
        completion_only_loss=True,
        packing=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )

    trainer.train()

    final_dir = os.path.join(out_dir, "final")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"[train] DONE -> {final_dir}", flush=True)


if __name__ == "__main__":
    main()
