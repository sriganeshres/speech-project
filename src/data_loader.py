"""
Data loading and preprocessing utilities for ASR training
"""

import os
import json
import torch
import librosa
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import Wav2Vec2Processor
from pathlib import Path


class IndicASRDataset(Dataset):
    """
    Dataset for INDIC-ASR corpus with transcriptions from metadata.json
    """
    
    def __init__(
        self,
        data_dir: str,
        processor: Wav2Vec2Processor,
        metadata_path: str = None,
        sample_rate: int = 16000,
        max_duration: float = 20.0,
    ):
        self.data_dir = Path(data_dir)
        self.processor = processor
        self.sample_rate = sample_rate
        self.max_duration = max_duration
        
        # Load metadata
        if metadata_path is None:
            metadata_path = self.data_dir / "metadata.json"
        
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        # Create mapping: audio_path -> transcription
        self.text_map = {}
        for entry in self.metadata:
            audio_path = entry["audio"]
            self.text_map[audio_path] = entry["text"]
        
        # Load audio files from data_dir
        self.audio_files = list(self.data_dir.glob("**/*.wav"))
        
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx: int):
        audio_path = self.audio_files[idx]
        
        # Load audio
        speech_array, sr = librosa.load(str(audio_path), sr=self.sample_rate)
        
        # Truncate to max duration
        max_samples = int(self.max_duration * self.sample_rate)
        speech_array = speech_array[:max_samples]
        
        # Process audio to get input_values
        inputs = self.processor(
            speech_array,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
        )
        
        # Get transcription text from metadata
        audio_rel_path = str(audio_path.relative_to(self.data_dir.parent))
        text = self.text_map.get(audio_rel_path, "")

        if text == "":
            print("Missing text for:", audio_rel_path)
        
        # Encode text as labels using tokenizer
        labels = self.processor.tokenizer(
            text,
            return_tensors="pt",
            padding=False,
            truncation=True
        )
        
        return {
            "input_values": inputs["input_values"].squeeze(0),
            "labels": labels["input_ids"].squeeze(0),
        }


class LibriSpeechDataset(Dataset):
    """
    Dataset wrapper for LibriSpeech corpus
    """
    
    def __init__(
        self,
        data_dir: str,
        processor: Wav2Vec2Processor,
        sample_rate: int = 16000,
        max_duration: float = 20.0,
    ):
        self.data_dir = Path(data_dir)
        self.processor = processor
        self.sample_rate = sample_rate
        self.max_duration = max_duration
        self.audio_files = list(self.data_dir.glob("**/*.flac")) + list(self.data_dir.glob("**/*.wav"))
        
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx: int):
        audio_path = self.audio_files[idx]
        
        try:
            speech_array, sr = librosa.load(str(audio_path), sr=self.sample_rate)
            max_samples = int(self.max_duration * self.sample_rate)
            speech_array = speech_array[:max_samples]
            
            inputs = self.processor(
                speech_array,
                sampling_rate=self.sample_rate,
                return_tensors="pt",
            )
            
            # LibriSpeech: try to read transcription from .trans.txt file
            text = ""
            trans_file = audio_path.parent / (audio_path.stem + ".txt")
            if trans_file.exists():
                with open(trans_file, 'r') as f:
                    text = f.read().strip()
            
            # Encode text as labels using tokenizer
            labels = self.processor.tokenizer(
                text,
                return_tensors="pt",
                padding=False,
                truncation=True
            )
            
            return {
                "input_values": inputs["input_values"].squeeze(),
                "labels": labels["input_ids"].squeeze(0),
            }
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            return None


def get_data_loaders(
    config: dict,
    batch_size: int = 16,
    num_workers: int = 4,
    train_split: float = 0.8,
):
    """
    Create data loaders for training and validation
    """
    from transformers import Wav2Vec2Processor
    
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
    
    # Load INDIC-ASR dataset
    indic_asr_path = config.get("indic_asr_path", "data/INDIC-ASR")
    if os.path.exists(indic_asr_path):
        metadata_path = os.path.join(indic_asr_path, "metadata.json")
        indic_dataset = IndicASRDataset(
            indic_asr_path,
            processor,
            metadata_path=metadata_path,
        )
    else:
        print(f"INDIC-ASR dataset not found at {indic_asr_path}")
        indic_dataset = None
    
    # Split dataset
    if indic_dataset:
        train_size = int(len(indic_dataset) * train_split)
        val_size = len(indic_dataset) - train_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            indic_dataset,
            [train_size, val_size],
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
        
        return train_loader, val_loader
    
    return None, None

