"""
LightningDataModule for image captioning dataset.
"""
import json
import os
from typing import Dict, Optional

import torch
import torchvision.transforms as transforms
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader

from .dataset import CaptionDataset


class CaptionDataModule(LightningDataModule):
    """
    DataModule for image captioning dataset.

    This DataModule handles loading and preprocessing of image captioning data
    for training, validation, and testing.

    Args:
        data_folder: Path to the folder containing the dataset files.
        data_name: Name of the dataset (used to construct file names).
        batch_size: Batch size for DataLoader.
        num_workers: Number of workers for DataLoader.
        pin_memory: Whether to pin memory for faster GPU transfer.
    """

    def __init__(
        self,
        data_folder: str = "/home/zhaoyeping/workspace-data/coco2014",
        data_name: str = "coco_5_cap_per_img_5_min_word_freq",
        batch_size: int = 32,
        num_workers: int = 1,
        pin_memory: bool = True,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.data_folder = data_folder
        self.data_name = data_name
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        # Transforms
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        self.transform = transforms.Compose([self.normalize])

        # Will be populated in setup()
        self.word_map: Optional[Dict[str, int]] = None
        self.vocab_size: int = 0

    def setup(self, stage: Optional[str] = None) -> None:
        """
        Load word map and compute vocabulary size.

        Args:
            stage: Current stage ('fit', 'validate', 'test', or None).
        """
        word_map_file = os.path.join(
            self.data_folder, 'WORDMAP_' + self.data_name + '.json'
        )
        with open(word_map_file, 'r') as f:
            self.word_map = json.load(f)
        self.vocab_size = len(self.word_map)

    def _create_dataset(self, split: str) -> CaptionDataset:
        """
        Create a CaptionDataset for the given split.

        Args:
            split: Dataset split ('TRAIN', 'VAL', or 'TEST').

        Returns:
            CaptionDataset instance.
        """
        return CaptionDataset(
            self.data_folder,
            self.data_name,
            split,
            transform=self.transform
        )

    def train_dataloader(self) -> DataLoader:
        """
        Create the training DataLoader.

        Returns:
            DataLoader for training data.
        """
        train_dataset = self._create_dataset('TRAIN')
        return DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def val_dataloader(self) -> DataLoader:
        """
        Create the validation DataLoader.

        Returns:
            DataLoader for validation data.
        """
        val_dataset = self._create_dataset('VAL')
        return DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def test_dataloader(self) -> DataLoader:
        """
        Create the test DataLoader.

        Returns:
            DataLoader for test data.
        """
        test_dataset = self._create_dataset('TEST')
        return DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    @property
    def rev_word_map(self) -> Dict[int, str]:
        """
        Get the reverse word map (index to word).

        Returns:
            Dictionary mapping word indices to words.

        Raises:
            RuntimeError: If word_map has not been loaded yet.
        """
        if self.word_map is None:
            raise RuntimeError("word_map not loaded. Call setup() first.")
        return {v: k for k, v in self.word_map.items()}

    def get_word_map(self) -> Dict[str, int]:
        """
        Get the word map (word to index).

        Returns:
            Dictionary mapping words to indices.

        Raises:
            RuntimeError: If word_map has not been loaded yet.
        """
        if self.word_map is None:
            raise RuntimeError("word_map not loaded. Call setup() first.")
        return self.word_map