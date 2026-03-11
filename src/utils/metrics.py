"""
Metrics computation utilities for image captioning.
"""
import torch
from typing import Union
from torch.nn.utils.rnn import PackedSequence


def compute_accuracy(scores: Union[torch.Tensor, PackedSequence], targets: Union[torch.Tensor, PackedSequence], k: int) -> float:
    """
    Compute top-k accuracy.

    Args:
        scores: Tensor or PackedSequence of shape (N, vocab_size)
        targets: Tensor or PackedSequence of shape (N,)
        k: top-k value

    Returns:
        top-k accuracy percentage
    """
    # Handle PackedSequence
    if hasattr(scores, 'data'):
        scores = scores.data
    if hasattr(targets, 'data'):
        targets = targets.data

    batch_size = targets.size(0)
    _, ind = scores.topk(k, 1, True, True)
    correct = ind.eq(targets.view(-1, 1).expand_as(ind))
    correct_total = correct.view(-1).float().sum()
    return correct_total.item() * (100.0 / batch_size)
