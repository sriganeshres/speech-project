#!/usr/bin/env python3
"""
Inference script for Accent-Robust ASR
"""

import torch
import librosa
import argparse
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from peft import PeftModel


def transcribe(audio_path: str, model_id: str, device: str = "cuda"):
    """
    Transcribe audio file using the trained model
    """
    
    # Load processor and model
    processor = Wav2Vec2Processor.from_pretrained(model_id) 
    
    try:
        # Try loading as LoRA model
        base_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base")

        model = PeftModel.from_pretrained(base_model, model_id)
        model = model.merge_and_unload()
    except:
        # Fallback to standard loading
        model = Wav2Vec2ForCTC.from_pretrained(model_id)
    
    model = model.to(device)
    model.eval()
    
    # Load audio
    print(f"[*] Loading audio: {audio_path}")
    speech_array, sr = librosa.load(audio_path, sr=16000)
    
    # Process
    inputs = processor(speech_array, sampling_rate=16000, return_tensors="pt", padding="longest")
    input_values = inputs.input_values.to(device)
    
    # Inference
    with torch.no_grad():
        logits = model(input_values).logits
    
    # Decode
    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.batch_decode(predicted_ids)
    
    return transcription[0]


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Using device: {device}")
    
    transcription = transcribe(args.audio, args.model, device)
    
    print(f"\n[Result]")
    print(f"Transcription: {transcription}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transcribe audio using Accent-Robust ASR")
    parser.add_argument("audio", type=str, help="Path to audio file")
    parser.add_argument(
        "--model",
        type=str,
        default="models/accent-robust-asr",
        help="Path or HuggingFace model ID",
    )
    args = parser.parse_args()
    
    main(args)

