"""
Evaluation metrics and fairness assessment
"""

import numpy as np
from collections import defaultdict
from typing import Dict, List


def compute_wer(reference: str, hypothesis: str) -> float:
    """
    Compute Word Error Rate (WER) between reference and hypothesis
    """
    from difflib import SequenceMatcher
    
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()
    
    matcher = SequenceMatcher(None, ref_words, hyp_words)
    matches = sum(block.size for block in matcher.get_matching_blocks())
    
    wer = 1.0 - (matches / max(len(ref_words), len(hyp_words)))
    return wer


def compute_cer(reference: str, hypothesis: str) -> float:
    """
    Compute Character Error Rate (CER)
    """
    from difflib import SequenceMatcher
    
    ref_chars = reference.lower()
    hyp_chars = hypothesis.lower()
    
    matcher = SequenceMatcher(None, ref_chars, hyp_chars)
    matches = sum(block.size for block in matcher.get_matching_blocks())
    
    cer = 1.0 - (matches / max(len(ref_chars), len(hyp_chars)))
    return cer


class FairnessEvaluator:
    """
    Evaluate fairness metrics across demographic groups (accents, gender, etc.)
    """
    
    def __init__(self):
        self.results_by_group = defaultdict(list)
        self.metrics = {}
    
    def add_sample(self, group: str, wer: float, cer: float):
        """Add evaluation result for a sample"""
        self.results_by_group[group].append({"wer": wer, "cer": cer})
    
    def compute_fairness_metrics(self) -> Dict:
        """
        Compute fairness metrics:
        - Demographic parity gap: max_wer - min_wer
        - Equalized odds: ratio of worst to best group WER
        """
        
        group_wers = {}
        group_cers = {}
        
        for group, results in self.results_by_group.items():
            wers = [r["wer"] for r in results]
            cers = [r["cer"] for r in results]
            
            group_wers[group] = {
                "mean": np.mean(wers),
                "std": np.std(wers),
                "min": np.min(wers),
                "max": np.max(wers),
            }
            
            group_cers[group] = {
                "mean": np.mean(cers),
                "std": np.std(cers),
                "min": np.min(cers),
                "max": np.max(cers),
            }
        
        # Demographic parity gap
        all_means = [g["mean"] for g in group_wers.values()]
        parity_gap = max(all_means) - min(all_means)
        
        # Equalized odds ratio
        equalized_odds = max(all_means) / min(all_means) if min(all_means) > 0 else float('inf')
        
        self.metrics = {
            "group_wers": group_wers,
            "group_cers": group_cers,
            "demographic_parity_gap": parity_gap,
            "equalized_odds_ratio": equalized_odds,
            "num_groups": len(group_wers),
        }
        
        return self.metrics
    
    def print_report(self):
        """Print fairness evaluation report"""
        if not self.metrics:
            self.compute_fairness_metrics()
        
        print("\n" + "="*60)
        print("FAIRNESS EVALUATION REPORT")
        print("="*60)
        
        print("\nPer-Group Performance (WER):")
        for group, stats in self.metrics["group_wers"].items():
            print(f"  {group:20s}: {stats['mean']:.4f} ± {stats['std']:.4f}")
        
        print(f"\nDemographic Parity Gap (WER): {self.metrics['demographic_parity_gap']:.4f}")
        print(f"Equalized Odds Ratio: {self.metrics['equalized_odds_ratio']:.4f}")
        print("="*60 + "\n")


class AttentionVisualizer:
    """
    Visualize attention maps for error analysis
    """
    
    @staticmethod
    def plot_attention(attention_weights, audio_path: str = None):
        """
        Plot attention weights to identify which segments drive predictions
        """
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 4))
        plt.imshow(attention_weights, aspect='auto', cmap='viridis')
        plt.colorbar(label='Attention Weight')
        plt.xlabel('Encoder Position')
        plt.ylabel('Decoder Position')
        plt.title(f'Attention Map - {audio_path or "Unknown"}')
        plt.tight_layout()
        
        return plt
