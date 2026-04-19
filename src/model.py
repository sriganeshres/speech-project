"""
Accent-Robust ASR Model with LoRA Adaptation
"""

import torch
import torch.nn as nn
from transformers import Wav2Vec2PreTrainedModel, Wav2Vec2Config
from peft import get_peft_model, LoraConfig, TaskType


class AccentAdaptiveASR(Wav2Vec2PreTrainedModel):
    """
    Wav2Vec2 model with LoRA adapters for accent adaptation
    """
    
    def __init__(self, config: Wav2Vec2Config, num_accents: int = 5):
        super().__init__(config)
        self.num_accents = num_accents
        self.wav2vec2 = self.wav2vec2
        
        # CTC Loss head
        self.ctc_linear = nn.Linear(config.hidden_size, 32)  # Vocab size
        
        # Accent classifier for multi-task learning
        self.accent_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_accents)
        )
        
        self.loss_fn = nn.CTCLoss(zero_infinity=True)
        self.accent_loss_fn = nn.CrossEntropyLoss()
        
    def forward(
        self,
        input_values,
        attention_mask=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        labels=None,
        accent_labels=None,
    ):
        """
        Forward pass with CTC loss and accent classification
        """
        outputs = self.wav2vec2(
            input_values,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        hidden_states = outputs[0]
        
        # CTC logits
        logits = self.ctc_linear(hidden_states)
        
        # Accent classification
        accent_logits = self.accent_classifier(hidden_states.mean(dim=1))
        
        loss = None
        if labels is not None:
            loss_ctc = self.loss_fn(
                torch.log_softmax(logits, dim=-1).transpose(0, 1),
                labels,
                input_lengths=attention_mask.sum(dim=-1) if attention_mask is not None else None,
                target_lengths=torch.ones(labels.shape[0], dtype=torch.long) * labels.shape[1]
            )
            
            loss = loss_ctc
            
            if accent_labels is not None:
                loss_accent = self.accent_loss_fn(accent_logits, accent_labels)
                loss = loss_ctc + 0.3 * loss_accent  # Multi-task loss
        
        return {
            "loss": loss,
            "logits": logits,
            "accent_logits": accent_logits,
            "hidden_states": hidden_states,
        }


def create_lora_model(model_name: str, num_accents: int = 5):
    """
    Create a model with LoRA adapters for efficient fine-tuning
    """
    from transformers import Wav2Vec2ForCTC
    
    # Load base model
    model = Wav2Vec2ForCTC.from_pretrained(model_name)
    
    # Configure LoRA
    peft_config = LoraConfig(
        task_type=TaskType.TOKEN_CLS,
        r=8,  # LoRA rank
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj"],  # Target attention layers
        bias="none",
    )
    
    # Apply LoRA
    model = get_peft_model(model, peft_config)
    print(f"Model trainable params: {model.print_trainable_parameters()}")
    
    return model
