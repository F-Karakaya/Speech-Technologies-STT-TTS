import logging
import numpy as np

logger = logging.getLogger(__name__)

"""
WER/CER Metric Module
=====================

Purpose:
    - Computes Word Error Rate (WER) and Character Error Rate (CER).
    - These are the standard metrics for ASR (Automatic Speech Recognition) accuracy.

Algorithm:
    - Uses Levenshtein Distance (Edit Distance) dynamic programming algorithm.
    - WER = (S + D + I) / N
        - S: Substitutions
        - D: Deletions
        - I: Insertions
        - N: Number of words in reference
"""

def levenshtein_distance(ref, hyp):
    """
    Computes Levenshtein distance between two sequences (strings or lists of strings).
    """
    m, n = len(ref), len(hyp)
    # Create DP table
    d = np.zeros((m + 1, n + 1), dtype=np.int32)
    
    for i in range(m + 1):
        d[i, 0] = i
    for j in range(n + 1):
        d[0, j] = j
        
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref[i - 1] == hyp[j - 1]:
                cost = 0
            else:
                cost = 1
            
            d[i, j] = min(
                d[i - 1, j] + 1,      # Deletion
                d[i, j - 1] + 1,      # Insertion
                d[i - 1, j - 1] + cost # Substitution
            )
            
    return d[m, n]

def compute_wer(reference: str, hypothesis: str) -> float:
    """
    Computes Word Error Rate.
    """
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()
    
    if len(ref_words) == 0:
        return float(len(hyp_words))
        
    edit_dist = levenshtein_distance(ref_words, hyp_words)
    return float(edit_dist) / len(ref_words)

def compute_cer(reference: str, hypothesis: str) -> float:
    """
    Computes Character Error Rate.
    """
    ref_chars = list(reference.lower())
    hyp_chars = list(hypothesis.lower())
    
    if len(ref_chars) == 0:
        return float(len(hyp_chars))
        
    edit_dist = levenshtein_distance(ref_chars, hyp_chars)
    return float(edit_dist) / len(ref_chars)
