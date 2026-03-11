"""
LightningModule for image captioning model.
"""
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from pytorch_lightning import LightningModule
from torch.nn.utils.rnn import pack_padded_sequence

from src.models import DecoderWithAttention, Encoder


def compute_accuracy(
    scores: torch.Tensor, targets: torch.Tensor, k: int
) -> float:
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


class ImageCaptioningLitModule(LightningModule):
    """
    LightningModule for Show, Attend and Tell image captioning model.

    This module implements the training, validation, and testing logic
    for an image captioning model with attention mechanism.

    Args:
        vocab_size: Size of the vocabulary. If not provided, will be inferred
            from word_map or word_map_path.
        emb_dim: Dimension of word embeddings.
        attention_dim: Dimension of attention network.
        decoder_dim: Dimension of decoder RNN.
        encoder_dim: Dimension of encoder output (ResNet feature dimension).
        dropout: Dropout probability.
        encoder_lr: Learning rate for encoder (when fine-tuning).
        decoder_lr: Learning rate for decoder.
        alpha_c: Regularization weight for attention doubly stochastic.
        fine_tune_encoder: Whether to fine-tune the encoder.
        word_map: Dictionary mapping words to indices.
        word_map_path: Path to JSON file containing word map.
    """

    def __init__(
        self,
        vocab_size: int = 0,
        emb_dim: int = 512,
        attention_dim: int = 512,
        decoder_dim: int = 512,
        encoder_dim: int = 2048,
        dropout: float = 0.5,
        encoder_lr: float = 1e-4,
        decoder_lr: float = 4e-4,
        alpha_c: float = 1.0,
        fine_tune_encoder: bool = False,
        word_map: Optional[Dict[str, int]] = None,
        word_map_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=['word_map'])

        # Store parameters
        self.emb_dim = emb_dim
        self.attention_dim = attention_dim
        self.decoder_dim = decoder_dim
        self.encoder_dim = encoder_dim
        self.dropout = dropout
        self.encoder_lr = encoder_lr
        self.decoder_lr = decoder_lr
        self.alpha_c = alpha_c
        self.fine_tune_encoder = fine_tune_encoder

        # Load word map
        self.word_map: Optional[Dict[str, int]] = word_map
        self.word_map_path = word_map_path

        if self.word_map is None and self.word_map_path is not None:
            with open(self.word_map_path, 'r') as f:
                self.word_map = json.load(f)

        # Compute vocab_size from word_map if not provided
        if vocab_size == 0 and self.word_map is not None:
            vocab_size = len(self.word_map)

        self.vocab_size = vocab_size

        # Model components (initialized in configure_model)
        self.encoder: Optional[Encoder] = None
        self.decoder: Optional[DecoderWithAttention] = None
        self.criterion: Optional[nn.Module] = None

        # For storing outputs
        self.validation_outputs: List[Dict[str, Any]] = []
        self.test_outputs: List[Dict[str, Any]] = []

    def configure_model(self) -> None:
        """
        Configure the model components.

        This method is called after setup() to allow model initialization
        with parameters that may depend on the datamodule.
        """
        if self.encoder is not None:
            # Already configured
            return

        self.encoder = Encoder()
        self.decoder = DecoderWithAttention(
            attention_dim=self.attention_dim,
            embed_dim=self.emb_dim,
            decoder_dim=self.decoder_dim,
            vocab_size=self.vocab_size,
            encoder_dim=self.encoder_dim,
            dropout=self.dropout,
        )

        self.encoder.fine_tune(self.fine_tune_encoder)
        self.criterion = nn.CrossEntropyLoss()

    def on_fit_start(self) -> None:
        """
        Initialize CUDA context early to avoid cuBLAS warnings during training.

        This hook runs before any training/validation starts, ensuring the CUDA
        context is properly initialized.
        """
        if torch.cuda.is_available():
            # Initialize CUDA context by creating a dummy tensor on GPU
            # This prevents the "no current CUDA context" warning
            _ = torch.zeros(1, device='cuda')
            
            # Ensure model is configured
            self.configure_model()
            
            # Get current device
            device = torch.device('cuda')
            
            # Move model to device for warmup
            self.encoder = self.encoder.to(device)
            self.decoder = self.decoder.to(device)
            
            # Run a forward+backward pass to initialize cuBLAS handles
            self.encoder.train()
            self.decoder.train()
            
            dummy_images = torch.randn(1, 3, 256, 256, device=device)
            dummy_captions = torch.randint(0, self.vocab_size, (1, 10), device=device)
            dummy_lengths = torch.tensor([[10]], device=device)
            
            encoder_out = self.encoder(dummy_images)
            scores, _, _, _, _ = self.decoder(encoder_out, dummy_captions, dummy_lengths)
            loss = scores.mean()
            loss.backward()
            
            # Clear gradients
            self.encoder.zero_grad()
            self.decoder.zero_grad()

    def forward(
        self,
        images: torch.Tensor,
        captions: torch.Tensor,
        caption_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int], torch.Tensor, torch.Tensor]:
        """
        Forward pass through the model.

        Args:
            images: Input images tensor.
            captions: Encoded captions tensor.
            caption_lengths: Caption lengths tensor.

        Returns:
            Tuple of (scores, caps_sorted, decode_lengths, alphas, sort_ind).
        """
        self.configure_model()
        encoder_out = self.encoder(images)
        scores, caps_sorted, decode_lengths, alphas, sort_ind = self.decoder(
            encoder_out, captions, caption_lengths
        )
        return scores, caps_sorted, decode_lengths, alphas, sort_ind

    def training_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> Dict[str, Any]:
        """
        Training step.

        Args:
            batch: Tuple of (images, captions, caplens).
            batch_idx: Batch index.

        Returns:
            Dictionary containing loss and metrics.
        """
        self.configure_model()
        images, captions, caplens = batch

        encoder_out = self.encoder(images)
        scores, caps_sorted, decode_lengths, alphas, sort_ind = self.decoder(
            encoder_out, captions, caplens
        )

        targets = caps_sorted[:, 1:]

        if isinstance(decode_lengths, torch.Tensor):
            decode_lengths = decode_lengths.cpu().tolist()

        scores_packed = pack_padded_sequence(scores, decode_lengths, batch_first=True)
        targets_packed = pack_padded_sequence(targets, decode_lengths, batch_first=True)

        loss = self.criterion(
            scores_packed.data, targets_packed.data.to(scores_packed.data.device)
        )
        loss += self.alpha_c * ((1.0 - alphas.sum(dim=1)) ** 2).mean()

        top5 = compute_accuracy(
            scores_packed.data, targets_packed.data.to(scores_packed.data.device), 5
        )

        self.log(
            'train/loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True
        )
        self.log(
            'train/top5_acc', top5, on_step=True, on_epoch=True, prog_bar=True, logger=True
        )

        return {'loss': loss, 'top5': top5}

    def validation_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> None:
        """
        Validation step.

        Args:
            batch: Tuple of (images, captions, caplens, allcaps).
            batch_idx: Batch index.
        """
        self.configure_model()
        images, captions, caplens, allcaps = batch

        encoder_out = self.encoder(images)
        scores, caps_sorted, decode_lengths, alphas, sort_ind = self.decoder(
            encoder_out, captions, caplens
        )

        targets = caps_sorted[:, 1:]
        scores_copy = scores.clone()

        if isinstance(decode_lengths, torch.Tensor):
            decode_lengths = decode_lengths.cpu().tolist()

        scores_packed = pack_padded_sequence(scores, decode_lengths, batch_first=True)
        targets_packed = pack_padded_sequence(targets, decode_lengths, batch_first=True)

        loss = self.criterion(
            scores_packed.data, targets_packed.data.to(scores_packed.data.device)
        )
        loss += self.alpha_c * ((1.0 - alphas.sum(dim=1)) ** 2).mean()

        top5 = compute_accuracy(
            scores_packed.data, targets_packed.data.to(scores_packed.data.device), 5
        )

        # Prepare references for BLEU calculation
        allcaps = allcaps[sort_ind]
        references = []
        for j in range(allcaps.shape[0]):
            img_caps = allcaps[j].tolist()
            img_captions = list(
                map(
                    lambda c: [
                        w
                        for w in c
                        if w not in {self.word_map['<start>'], self.word_map['<pad>']}
                    ],
                    img_caps,
                )
            )
            references.append(img_captions)

        # Prepare hypotheses for BLEU calculation
        _, preds = torch.max(scores_copy, dim=2)
        preds = preds.tolist()
        hypotheses = []
        for j, _ in enumerate(preds):
            hypotheses.append(preds[j][: decode_lengths[j]])

        self.log('val/loss', loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log('val/top5_acc', top5, on_step=False, on_epoch=True, prog_bar=True, logger=True)

        self.validation_outputs.append({
            'loss': loss,
            'top5': top5,
            'references': references,
            'hypotheses': hypotheses,
        })

    def on_validation_epoch_end(self) -> None:
        """Compute BLEU-4 score at the end of validation epoch."""
        all_references: List[List[List[int]]] = []
        all_hypotheses: List[List[int]] = []

        for output in self.validation_outputs:
            all_references.extend(output['references'])
            all_hypotheses.extend(output['hypotheses'])

        if len(all_references) > 0 and len(all_hypotheses) > 0:
            smoothing = SmoothingFunction().method1
            bleu4 = corpus_bleu(
                all_references, all_hypotheses, smoothing_function=smoothing
            )
            self.log(
                'val/bleu4', bleu4, on_step=False, on_epoch=True, prog_bar=True, logger=True
            )

        self.validation_outputs = []

    def test_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> None:
        """
        Test step.

        Args:
            batch: Tuple of (images, captions, caplens, allcaps).
            batch_idx: Batch index.
        """
        self.configure_model()
        images, captions, caplens, allcaps = batch

        encoder_out = self.encoder(images)
        scores, caps_sorted, decode_lengths, alphas, sort_ind = self.decoder(
            encoder_out, captions, caplens
        )

        targets = caps_sorted[:, 1:]
        scores_copy = scores.clone()

        if isinstance(decode_lengths, torch.Tensor):
            decode_lengths = decode_lengths.cpu().tolist()

        scores_packed = pack_padded_sequence(scores, decode_lengths, batch_first=True)
        targets_packed = pack_padded_sequence(targets, decode_lengths, batch_first=True)

        loss = self.criterion(
            scores_packed.data, targets_packed.data.to(scores_packed.data.device)
        )
        loss += self.alpha_c * ((1.0 - alphas.sum(dim=1)) ** 2).mean()

        top5 = compute_accuracy(
            scores_packed.data, targets_packed.data.to(scores_packed.data.device), 5
        )

        # Prepare references for BLEU calculation
        allcaps = allcaps[sort_ind]
        references = []
        for j in range(allcaps.shape[0]):
            img_caps = allcaps[j].tolist()
            img_captions = list(
                map(
                    lambda c: [
                        w
                        for w in c
                        if w not in {self.word_map['<start>'], self.word_map['<pad>']}
                    ],
                    img_caps,
                )
            )
            references.append(img_captions)

        # Prepare hypotheses for BLEU calculation
        _, preds = torch.max(scores_copy, dim=2)
        preds = preds.tolist()
        hypotheses = []
        for j, _ in enumerate(preds):
            hypotheses.append(preds[j][: decode_lengths[j]])

        self.log('test/loss', loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log('test/top5_acc', top5, on_step=False, on_epoch=True, prog_bar=True, logger=True)

        self.test_outputs.append({
            'loss': loss,
            'top5': top5,
            'references': references,
            'hypotheses': hypotheses,
        })

    def on_test_epoch_end(self) -> None:
        """Compute BLEU-4 score at the end of test epoch."""
        all_references: List[List[List[int]]] = []
        all_hypotheses: List[List[int]] = []

        for output in self.test_outputs:
            all_references.extend(output['references'])
            all_hypotheses.extend(output['hypotheses'])

        if len(all_references) > 0 and len(all_hypotheses) > 0:
            smoothing = SmoothingFunction().method1
            bleu4 = corpus_bleu(
                all_references, all_hypotheses, smoothing_function=smoothing
            )
            self.log(
                'test/bleu4', bleu4, on_step=False, on_epoch=True, prog_bar=True, logger=True
            )

        self.test_outputs = []

    def configure_optimizers(self) -> List[torch.optim.Optimizer]:
        """
        Configure optimizers for the model.

        Returns:
            List of optimizers (decoder optimizer, and optionally encoder optimizer).
        """
        self.configure_model()
        decoder_params = list(self.decoder.parameters())
        encoder_params = list(self.encoder.parameters())

        decoder_optimizer = torch.optim.Adam(
            params=filter(lambda p: p.requires_grad, decoder_params),
            lr=self.decoder_lr,
        )

        optimizers = [decoder_optimizer]

        if self.fine_tune_encoder:
            encoder_optimizer = torch.optim.Adam(
                params=filter(lambda p: p.requires_grad, encoder_params),
                lr=self.encoder_lr,
            )
            optimizers.append(encoder_optimizer)

        return optimizers

    def get_encoder(self) -> Encoder:
        """Get the encoder model."""
        self.configure_model()
        return self.encoder

    def get_decoder(self) -> DecoderWithAttention:
        """Get the decoder model."""
        self.configure_model()
        return self.decoder