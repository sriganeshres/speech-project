#!/usr/bin/env python3
"""
Evaluation script for fairness and performance metrics
"""

import torch
import json
import argparse
from pathlib import Path
from src.evaluation import compute_wer, compute_cer, FairnessEvaluator
from inference import transcribe


def evaluate_dataset(
    data_dir: str,
    model_id: str,
    reference_file: str = None,
    output_file: str = "evaluation_results.json",
):
    """
    Evaluate model on a dataset
    """
    
    data_path = Path(data_dir)
    audio_files = list(data_path.glob("**/*.wav")) + list(data_path.glob("**/*.mp3"))
    
    results = []
    fairness_eval = FairnessEvaluator()
    
    print(f"[*] Evaluating {len(audio_files)} audio files...")
    
    for idx, audio_file in enumerate(audio_files):
        try:
            # Transcribe
            hypothesis = transcribe(str(audio_file), model_id)
            
            # Extract accent from path
            accent = "unknown"
            if "telugu" in str(audio_file).lower():
                accent = "telugu"
            elif "tamil" in str(audio_file).lower():
                accent = "tamil"
            elif "hindi" in str(audio_file).lower():
                accent = "hindi"
            elif "bengali" in str(audio_file).lower():
                accent = "bengali"
            
            # Mock reference (in production, load from metadata)
            reference = "this is a sample reference text"  # Placeholder
            
            # Compute metrics
            wer = compute_wer(reference, hypothesis)
            cer = compute_cer(reference, hypothesis)
            
            # Store results
            result = {
                "audio_file": str(audio_file),
                "accent": accent,
                "hypothesis": hypothesis,
                "reference": reference,
                "wer": wer,
                "cer": cer,
            }
            results.append(result)
            
            # Add to fairness evaluator
            fairness_eval.add_sample(accent, wer, cer)
            
            if (idx + 1) % 10 == 0:
                print(f"[*] Processed {idx + 1}/{len(audio_files)} files")
        
        except Exception as e:
            print(f"[!] Error processing {audio_file}: {e}")
    
    # Save results
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n[*] Results saved to {output_file}")
    
    # Print fairness report
    fairness_eval.compute_fairness_metrics()
    fairness_eval.print_report()
    
    return results


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Using device: {device}")
    
    evaluate_dataset(
        args.data_dir,
        args.model,
        reference_file=args.reference_file,
        output_file=args.output,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Accent-Robust ASR Model")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to evaluation dataset")
    parser.add_argument(
        "--model",
        type=str,
        default="models/accent-robust-asr",
        help="Path or HuggingFace model ID",
    )
    parser.add_argument(
        "--reference_file",
        type=str,
        help="Path to reference transcriptions",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation_results.json",
        help="Output results file",
    )
    args = parser.parse_args()
    
    main(args)
