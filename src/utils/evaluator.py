"""
Evaluator for image captioning models.
"""
import json
import os
from typing import Dict
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm
from nltk.translate.bleu_score import corpus_bleu

from src.data_modules import CaptionDataset
from src.models import Encoder, DecoderWithAttention
from .beam_search import BeamSearch


class CaptionEvaluator:
    """
    Evaluator for image captioning models using BLEU score.
    """

    def __init__(
        self,
        encoder: Encoder,
        decoder: DecoderWithAttention,
        word_map: Dict[str, int],
        data_folder: str,
        data_name: str,
        beam_size: int = 1,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Initialize the evaluator.

        Args:
            encoder: Encoder model
            decoder: Decoder model
            word_map: Word to index mapping
            data_folder: Folder containing the data
            data_name: Name of the dataset
            beam_size: Beam size for decoding
            device: Device to run evaluation on
        """
        self.device = device
        self.beam_size = beam_size
        self.word_map = word_map

        self.encoder = encoder.to(device)
        self.decoder = decoder.to(device)
        self.encoder.eval()
        self.decoder.eval()

        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        self.test_dataset = CaptionDataset(
            data_folder,
            data_name,
            'TEST',
            transform=transforms.Compose([self.normalize])
        )

    def evaluate(self) -> float:
        """
        Evaluate the model on the test set.

        Returns:
            BLEU-4 score
        """
        references = []
        hypotheses = []

        test_loader = DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=1,
            pin_memory=True
        )

        beam_search = BeamSearch(
            self.encoder,
            self.decoder,
            self.word_map,
            device=self.device,
            beam_size=self.beam_size
        )

        for image, caps, caplens, allcaps in tqdm(test_loader, desc="EVALUATING"):
            image = image.to(self.device)

            seq = beam_search.search(image)

            img_caps = allcaps[0].tolist()
            img_captions = list(
                map(
                    lambda c: [
                        w for w in c
                        if w not in {
                            self.word_map['<start>'],
                            self.word_map['<end>'],
                            self.word_map['<pad>']
                        }
                    ],
                    img_caps
                )
            )
            references.append(img_captions)

            hypotheses.append(
                [w for w in seq if w not in {
                    self.word_map['<start>'],
                    self.word_map['<end>'],
                    self.word_map['<pad>']
                }]
            )

        bleu4 = corpus_bleu(references, hypotheses)
        return bleu4
