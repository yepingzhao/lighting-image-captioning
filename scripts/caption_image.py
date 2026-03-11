#!/usr/bin/env python
"""
Image captioning inference script with callback support.

Generates captions for images using a trained model with support for
various callbacks for logging, timing, visualization, and more.

Usage:
    # Basic usage
    python scripts/caption_image.py -i img/example.jpg -m checkpoints/best.ckpt -wm data/word_map.json

    # With timing and visualization
    python scripts/caption_image.py -i img/example.jpg -m checkpoints/best.ckpt -wm data/word_map.json \
        --timing --visualize

    # Save captions to file
    python scripts/caption_image.py -i img/example.jpg -m checkpoints/best.ckpt -wm data/word_map.json \
        --save-captions output/captions.jsonl
"""
import sys
import os
import argparse
import json
import time
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Encoder, DecoderWithAttention
from src.callbacks.inference_callbacks import (
    InferenceCallback,
    CallbackRunner,
    LoggingCallback,
    TimingCallback,
    AttentionVisualizationCallback,
    SaveCaptionCallback,
    ProgressCallback,
)


class ImageCaptioner:
    """
    Image captioning inference with callback support.
    """

    def __init__(
        self,
        encoder: Encoder,
        decoder: DecoderWithAttention,
        word_map: Dict[str, int],
        device: torch.device = None,
        callbacks: Optional[List[InferenceCallback]] = None
    ):
        """
        Initialize the captioner.

        Args:
            encoder: Encoder model
            decoder: Decoder model
            word_map: Word to index mapping
            device: Device to run on
            callbacks: List of inference callbacks
        """
        self.encoder = encoder
        self.decoder = decoder
        self.word_map = word_map
        self.rev_word_map = {v: k for k, v in word_map.items()}
        self.vocab_size = len(word_map)
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.callbacks = CallbackRunner(callbacks or [])

        # Move models to device and set to eval mode
        self.encoder = self.encoder.to(self.device)
        self.decoder = self.decoder.to(self.device)
        self.encoder.eval()
        self.decoder.eval()

        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def add_callback(self, callback: InferenceCallback) -> None:
        """Add a callback."""
        self.callbacks.add_callback(callback)

    def remove_callback(self, callback: InferenceCallback) -> None:
        """Remove a callback."""
        self.callbacks.remove_callback(callback)

    def load_image(self, image_path: str) -> Tuple[np.ndarray, Image.Image]:
        """
        Load and prepare image.

        Args:
            image_path: Path to image

        Returns:
            Tuple of (raw numpy array, PIL Image)
        """
        img = np.array(Image.open(image_path))

        # Handle grayscale images
        if len(img.shape) == 2:
            img = img[:, :, np.newaxis]
            img = np.concatenate([img, img, img], axis=2)

        # Resize
        pil_img = Image.fromarray(img)
        pil_img = pil_img.resize((256, 256), Image.BILINEAR)

        return img, pil_img

    def preprocess_image(self, img: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for model input.

        Args:
            img: Raw image array (256, 256, 3)

        Returns:
            Preprocessed tensor (1, 3, 256, 256)
        """
        # HWC -> CHW
        img = img.transpose(2, 0, 1)
        img = img / 255.
        img = torch.FloatTensor(img).to(self.device)

        # Normalize
        img = self.transform(img)
        img = img.unsqueeze(0)

        return img

    def caption_image(
        self,
        image_path: str,
        beam_size: int = 5,
        max_length: int = 50
    ) -> Tuple[str, List[str], List[int], torch.Tensor]:
        """
        Generate caption for an image.

        Args:
            image_path: Path to image
            beam_size: Beam search size
            max_length: Maximum caption length

        Returns:
            Tuple of (caption string, word tokens, word indices, attention weights)
        """
        context = {
            'image_path': image_path,
            'beam_size': beam_size,
            'word_map': self.word_map,
            'rev_word_map': self.rev_word_map
        }

        # Inference start
        self.callbacks.run('on_inference_start', context)

        # Load image
        raw_img, pil_img = self.load_image(image_path)
        context['pil_image'] = pil_img
        context['raw_image'] = raw_img
        self.callbacks.run('on_image_loaded', context)

        # Preprocess
        img_tensor = self.preprocess_image(raw_img)
        context['preprocessed_image'] = img_tensor
        self.callbacks.run('on_image_preprocessed', context)

        # Encode
        self.callbacks.run('on_encode_start', context)
        with torch.no_grad():
            encoder_out = self.encoder(img_tensor)
        context['encoder_output'] = encoder_out
        self.callbacks.run('on_encode_end', context)

        # Decode with beam search
        self.callbacks.run('on_decode_start', context)
        seq, alphas = self._beam_search(encoder_out, beam_size, max_length, context)
        context['sequence'] = seq
        context['attention_weights'] = alphas
        self.callbacks.run('on_decode_end', context)

        # Generate caption string
        tokens = [
            self.rev_word_map[idx]
            for idx in seq
            if idx not in {
                self.word_map.get('<start>', -1),
                self.word_map.get('<end>', -1),
                self.word_map.get('<pad>', -1)
            }
        ]
        caption = ' '.join(tokens)

        context['caption'] = caption
        context['tokens'] = tokens
        self.callbacks.run('on_caption_generated', context)

        # Inference end
        self.callbacks.run('on_inference_end', context)

        return caption, tokens, seq, alphas

    def _beam_search(
        self,
        encoder_out: torch.Tensor,
        beam_size: int,
        max_length: int,
        context: Dict[str, Any]
    ) -> Tuple[List[int], torch.Tensor]:
        """
        Perform beam search decoding.

        Args:
            encoder_out: Encoder output (1, enc_image_size, enc_image_size, encoder_dim)
            beam_size: Beam size
            max_length: Maximum caption length
            context: Context dict for callbacks

        Returns:
            Tuple of (word indices, attention weights)
        """
        enc_image_size = encoder_out.size(1)
        encoder_dim = encoder_out.size(3)

        # Flatten encoder output
        encoder_out = encoder_out.view(1, -1, encoder_dim)
        num_pixels = encoder_out.size(1)

        # Expand for beam search
        encoder_out = encoder_out.expand(beam_size, num_pixels, encoder_dim)

        # Initialize
        k_prev_words = torch.LongTensor([[self.word_map['<start>']]] * beam_size).to(self.device)
        seqs = k_prev_words
        seqs_alpha = torch.ones(beam_size, 1, enc_image_size, enc_image_size).to(self.device)
        top_k_scores = torch.zeros(beam_size, 1).to(self.device)

        # Completed sequences
        complete_seqs = []
        complete_seqs_alpha = []
        complete_seqs_scores = []

        # Initialize hidden state
        h, c = self.decoder.init_hidden_state(encoder_out)

        step = 1
        k = beam_size

        while True:
            # Embedding
            embeddings = self.decoder.embedding(k_prev_words).squeeze(1)

            # Attention
            awe, alpha = self.decoder.attention(encoder_out, h)
            alpha = alpha.view(-1, enc_image_size, enc_image_size)

            # Gating
            gate = self.decoder.sigmoid(self.decoder.f_beta(h))
            awe = gate * awe

            # Decode step
            h, c = self.decoder.decode_step(
                torch.cat([embeddings, awe], dim=1),
                (h, c)
            )

            # Scores
            scores = self.decoder.fc(h)
            scores = F.log_softmax(scores, dim=1)
            scores = top_k_scores.expand_as(scores) + scores

            # Top k
            if step == 1:
                top_k_scores, top_k_words = scores[0].topk(k, 0, True, True)
            else:
                top_k_scores, top_k_words = scores.view(-1).topk(k, 0, True, True)

            # Convert to prev and next word indices
            prev_word_inds = top_k_words // self.vocab_size
            next_word_inds = top_k_words % self.vocab_size

            # Update sequences
            seqs = torch.cat([seqs[prev_word_inds], next_word_inds.unsqueeze(1)], dim=1)
            seqs_alpha = torch.cat(
                [seqs_alpha[prev_word_inds], alpha[prev_word_inds].unsqueeze(1)],
                dim=1
            )

            # Check for complete sequences
            incomplete_inds = [
                ind for ind, next_word in enumerate(next_word_inds)
                if next_word != self.word_map['<end>']
            ]
            complete_inds = list(set(range(len(next_word_inds))) - set(incomplete_inds))

            # Save complete sequences
            if len(complete_inds) > 0:
                complete_seqs.extend(seqs[complete_inds].tolist())
                complete_seqs_alpha.extend(seqs_alpha[complete_inds].tolist())
                complete_seqs_scores.extend(top_k_scores[complete_inds])

            # Reduce beam size
            k -= len(complete_inds)

            if k == 0:
                break

            # Update for next step
            seqs = seqs[incomplete_inds]
            seqs_alpha = seqs_alpha[incomplete_inds]
            h = h[prev_word_inds[incomplete_inds]]
            c = c[prev_word_inds[incomplete_inds]]
            encoder_out = encoder_out[prev_word_inds[incomplete_inds]]
            top_k_scores = top_k_scores[incomplete_inds].unsqueeze(1)
            k_prev_words = next_word_inds[incomplete_inds].unsqueeze(1)

            # Callback for decode step
            if len(incomplete_inds) > 0:
                word_idx = next_word_inds[incomplete_inds[0]].item()
                context['step'] = step
                context['word_index'] = word_idx
                context['word'] = self.rev_word_map.get(word_idx, '<unk>')
                context['attention_weights'] = alpha
                context['scores'] = top_k_scores.squeeze(1)
                self.callbacks.run('on_decode_step', context)

            if step > max_length:
                break

            step += 1

        # Select best sequence
        if not complete_seqs:
            # Fallback to current sequences if none completed
            i = top_k_scores.argmax().item()
            seq = seqs[i].tolist()
            alphas = seqs_alpha[i]
        else:
            i = complete_seqs_scores.index(max(complete_seqs_scores))
            seq = complete_seqs[i]
            alphas = torch.FloatTensor(complete_seqs_alpha[i])

        return seq, alphas


def load_models(checkpoint_path: str, device: torch.device) -> Tuple[Encoder, DecoderWithAttention]:
    """
    Load encoder and decoder from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint
        device: Device to load models on

    Returns:
        Tuple of (encoder, decoder)
    """
    checkpoint = torch.load(checkpoint_path, map_location=str(device))

    encoder = checkpoint['encoder']
    decoder = checkpoint['decoder']

    encoder = encoder.to(device)
    decoder = decoder.to(device)

    encoder.eval()
    decoder.eval()

    return encoder, decoder


def main():
    parser = argparse.ArgumentParser(
        description='Generate caption for an image with callback support'
    )

    # Required arguments
    parser.add_argument('--img', '-i', required=True, help='Path to image')
    parser.add_argument('--model', '-m', required=True, help='Path to model checkpoint')
    parser.add_argument('--word_map', '-wm', required=True, help='Path to word map JSON')

    # Optional arguments
    parser.add_argument('--beam_size', '-b', default=5, type=int,
                        help='Beam size for beam search (default: 5)')
    parser.add_argument('--device', default='cuda', help='Device to run on')
    parser.add_argument('--max_length', default=50, type=int,
                        help='Maximum caption length')

    # Callback options
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Enable verbose logging')
    parser.add_argument('--timing', action='store_true',
                        help='Enable timing callback')
    parser.add_argument('--visualize', action='store_true',
                        help='Visualize attention weights')
    parser.add_argument('--save_attention', type=str, default=None,
                        help='Directory to save attention visualizations')
    parser.add_argument('--no_smooth', dest='smooth', action='store_false',
                        help='Do not smooth attention overlay')
    parser.add_argument('--save_captions', type=str, default=None,
                        help='File to save generated captions (JSONL format)')
    parser.add_argument('--progress', action='store_true',
                        help='Show decoding progress')

    args = parser.parse_args()

    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load models
    print(f"Loading model from: {args.model}")
    encoder, decoder = load_models(args.model, device)

    # Load word map
    with open(args.word_map, 'r') as f:
        word_map = json.load(f)
    print(f"Loaded word map with {len(word_map)} words")

    # Setup callbacks
    callbacks = []

    if args.verbose:
        callbacks.append(LoggingCallback(verbose=True))

    if args.timing:
        callbacks.append(TimingCallback())

    if args.progress:
        callbacks.append(ProgressCallback())

    if args.visualize or args.save_attention:
        callbacks.append(AttentionVisualizationCallback(
            output_dir=args.save_attention,
            smooth=args.smooth,
            show=args.visualize,
            save=args.save_attention is not None
        ))

    if args.save_captions:
        callbacks.append(SaveCaptionCallback(args.save_captions))

    # Create captioner
    captioner = ImageCaptioner(
        encoder=encoder,
        decoder=decoder,
        word_map=word_map,
        device=device,
        callbacks=callbacks
    )

    # Generate caption
    caption, tokens, seq, alphas = captioner.caption_image(
        image_path=args.img,
        beam_size=args.beam_size,
        max_length=args.max_length
    )

    # Print result if not already printed by callback
    if not args.verbose:
        print(f"\nGenerated Caption: {caption}")


if __name__ == '__main__':
    # Import F for log_softmax in beam search
    import torch.nn.functional as F
    main()
