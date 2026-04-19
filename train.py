#!/usr/bin/env python3
"""
Training script for Accent-Robust ASR model
"""

import torch
import yaml
import argparse
from pathlib import Path
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC, TrainingArguments, Trainer
from peft import get_peft_model, LoraConfig, TaskType
from src.data_loader import get_data_loaders
from jiwer import wer

class DataCollatorCTCWithPadding:
    """Custom data collator for Wav2Vec2 with dynamic padding for CTC training"""
    def __init__(self, processor, padding=True):
        self.processor = processor
        self.padding = padding

    def __call__(self, features):
        # Extract input values (audio) and labels (token IDs)
        input_features = []
        label_ids = []
        
        for f in features:
            # Ensure input_values is at least 1D
            input_vals = f["input_values"]
            if input_vals.dim() == 0:
                input_vals = input_vals.unsqueeze(0)
            input_features.append({"input_values": input_vals})
            
            # Ensure labels is at least 1D
            labels = f["labels"]
            if labels.dim() == 0:
                labels = labels.unsqueeze(0)
            label_ids.append(labels)

        # Pad audio inputs using processor
        batch = self.processor.pad(
            input_features,
            padding=self.padding,
            return_tensors="pt",
        )

        # Proper CTC label padding
        labels_batch = self.processor.tokenizer.pad(
            {"input_ids": label_ids},
            padding=self.padding,
            return_tensors="pt",
        )

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        batch["labels"] = labels
        
        return batch


def load_config(config_path: str = "config.yaml"):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main(args):
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA device count:", torch.cuda.device_count())
    config = load_config(args.config)
    
    print("[*] Loading pretrained model and processor...")
    processor = Wav2Vec2Processor.from_pretrained(config['model']['pretrained_model'])
    model = Wav2Vec2ForCTC.from_pretrained(config['model']['pretrained_model'], use_safetensors=True)
    
    # Freeze backbone if configured
    if config['model']['freeze_backbone']:
        for param in model.wav2vec2.parameters():
            param.requires_grad = False
    
    # Apply LoRA
    print("[*] Applying LoRA adapters...")
    peft_config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=config['model']['lora_rank'],
        lora_alpha=config['model']['lora_alpha'],
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    model = get_peft_model(model, peft_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"[*] Model loaded on device: {device}")
    print(model.print_trainable_parameters())
    
    # Load data
    print("[*] Loading datasets...")
    train_loader, val_loader = get_data_loaders(
        config['data'],
        batch_size=config['training']['batch_size'],
    )
    
    if train_loader is None:
        print("[!] No training data found. Please ensure INDIC-ASR dataset is available.")
        return
    
    # Compute metrics function

    def compute_metrics(pred):
        logits = pred.predictions
        pred_ids = torch.argmax(torch.from_numpy(logits), dim=-1)
        pred_ids = pred_ids.cpu()

        pred_str = processor.batch_decode(pred_ids)

        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        label_str = processor.batch_decode(label_ids, group_tokens=False)

        wer_score = wer(label_str, pred_str)

        return {"wer": wer_score}

    compute_metrics=compute_metrics 
    # Data collator for CTC with padding
    data_collator = DataCollatorCTCWithPadding(
        processor=processor,
        padding=True,
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir="./models/accent-robust-asr",
        num_train_epochs=config['training']['num_epochs'],
        per_device_train_batch_size=config['training']['batch_size'],
        per_device_eval_batch_size=config['training']['batch_size'],
        gradient_accumulation_steps=config['training']['gradient_accumulation_steps'],
        learning_rate=float(config['training']['learning_rate']),
        warmup_steps=config['training']['warmup_steps'],
        weight_decay=0.01,

        logging_steps=100,

        # 🔥 FIX
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=500,
        save_steps=500,

        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_wer",
        greater_is_better=False,

        fp16=True,  # 🚀 IMPORTANT (A30 GPU)
        push_to_hub=False,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_loader.dataset,
        eval_dataset=val_loader.dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    # Train
    print("[*] Starting training...")
    trainer.train()
    
    print("[*] Training completed!")
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()

    model.save_pretrained(training_args.output_dir)
    processor.save_pretrained(training_args.output_dir)

    print(f"[*] Model saved to: {training_args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Accent-Robust ASR Model")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file",
    )
    args = parser.parse_args()
    
    main(args)

