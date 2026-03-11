"""
Configuration utilities for image captioning.

This module provides utility functions for loading configuration files.
For training configuration, use LightningCLI with YAML config files.

Example:
    # Train with config
    python main.py fit --config configs/config.yaml

    # Override parameters
    python main.py fit --config configs/config.yaml --model.emb_dim=768
"""
import json
import os
from typing import Dict


def load_word_map(data_folder: str, data_name: str) -> Dict[str, int]:
    """
    Load word map from JSON file.

    Args:
        data_folder: Path to the data folder.
        data_name: Name of the dataset.

    Returns:
        Dictionary mapping words to indices.
    """
    word_map_file = os.path.join(data_folder, 'WORDMAP_' + data_name + '.json')
    with open(word_map_file, 'r') as f:
        word_map = json.load(f)
    return word_map


def get_vocab_size(data_folder: str, data_name: str) -> int:
    """
    Get vocabulary size from word map.

    Args:
        data_folder: Path to the data folder.
        data_name: Name of the dataset.

    Returns:
        Vocabulary size.
    """
    word_map = load_word_map(data_folder, data_name)
    return len(word_map)


def get_rev_word_map(data_folder: str, data_name: str) -> Dict[int, str]:
    """
    Get reverse word map (index to word).

    Args:
        data_folder: Path to the data folder.
        data_name: Name of the dataset.

    Returns:
        Dictionary mapping indices to words.
    """
    word_map = load_word_map(data_folder, data_name)
    return {v: k for k, v in word_map.items()}