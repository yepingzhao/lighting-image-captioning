"""
Beam Search implementation for image captioning.
"""
import torch
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
from src.models import Encoder, DecoderWithAttention


class BeamSearch:
    """
    Beam Search decoder for image captioning.
    """

    def __init__(
        self,
        encoder: Encoder,
        decoder: DecoderWithAttention,
        word_map: Dict[str, int],
        device: str = 'cuda',
        beam_size: int = 1,
        max_caption_length: int = 50
    ):
        """
        Initialize BeamSearch.

        Args:
            encoder: Encoder model
            decoder: Decoder model
            word_map: Word to index mapping
            device: Device to run on
            beam_size: Beam size for search
            max_caption_length: Maximum caption length
        """
        self.encoder = encoder
        self.decoder = decoder
        self.word_map = word_map
        self.vocab_size = len(word_map)
        self.device = device
        self.beam_size = beam_size
        self.max_caption_length = max_caption_length

    def search(self, image: torch.Tensor) -> List[int]:
        """
        Perform beam search on a single image.

        Args:
            image: Input image tensor of shape (1, 3, 256, 256)

        Returns:
            List of word indices representing the caption
        """
        encoder_out = self.encoder(image)
        enc_image_size = encoder_out.size(1)
        encoder_dim = encoder_out.size(3)

        encoder_out = encoder_out.view(1, -1, encoder_dim)
        num_pixels = encoder_out.size(1)

        encoder_out = encoder_out.expand(self.beam_size, num_pixels, encoder_dim)

        k_prev_words = torch.LongTensor(
            [[self.word_map['<start>']]] * self.beam_size
        ).to(self.device)

        seqs = k_prev_words
        top_k_scores = torch.zeros(self.beam_size, 1).to(self.device)

        complete_seqs = []
        complete_seqs_scores = []

        step = 1
        h, c = self.decoder.init_hidden_state(encoder_out)

        while True:
            embeddings = self.decoder.embedding(k_prev_words).squeeze(1)

            awe, _ = self.decoder.attention(encoder_out, h)

            gate = self.decoder.sigmoid(self.decoder.f_beta(h))
            awe = gate * awe

            h, c = self.decoder.decode_step(
                torch.cat([embeddings, awe], dim=1),
                (h, c)
            )

            scores = self.decoder.fc(h)
            scores = F.log_softmax(scores, dim=1)

            scores = top_k_scores.expand_as(scores) + scores

            if step == 1:
                top_k_scores, top_k_words = scores[0].topk(self.beam_size, 0, True, True)
            else:
                top_k_scores, top_k_words = scores.view(-1).topk(self.beam_size, 0, True, True)

            prev_word_inds = top_k_words // self.vocab_size
            next_word_inds = top_k_words % self.vocab_size

            seqs = torch.cat([seqs[prev_word_inds], next_word_inds.unsqueeze(1)], dim=1)

            incomplete_inds = [
                ind for ind, next_word in enumerate(next_word_inds)
                if next_word != self.word_map['<end>']
            ]
            complete_inds = list(set(range(len(next_word_inds))) - set(incomplete_inds))

            if len(complete_inds) > 0:
                complete_seqs.extend(seqs[complete_inds].tolist())
                complete_seqs_scores.extend(top_k_scores[complete_inds])

            self.beam_size -= len(complete_inds)

            if self.beam_size == 0:
                break

            seqs = seqs[incomplete_inds]
            h = h[prev_word_inds[incomplete_inds]]
            c = c[prev_word_inds[incomplete_inds]]
            encoder_out = encoder_out[prev_word_inds[incomplete_inds]]
            top_k_scores = top_k_scores[incomplete_inds].unsqueeze(1)
            k_prev_words = next_word_inds[incomplete_inds].unsqueeze(1)

            if step > self.max_caption_length:
                break

            step += 1

        i = complete_seqs_scores.index(max(complete_seqs_scores))
        seq = complete_seqs[i]

        return seq

    def search_with_attention(
        self,
        image: torch.Tensor
    ) -> Tuple[List[int], torch.Tensor]:
        """
        Perform beam search with attention weights.

        Args:
            image: Input image tensor of shape (1, 3, 256, 256)

        Returns:
            Tuple of (caption word indices, attention weights)
        """
        encoder_out = self.encoder(image)
        enc_image_size = encoder_out.size(1)
        encoder_dim = encoder_out.size(3)

        k = self.beam_size

        encoder_out = encoder_out.view(1, -1, encoder_dim)
        num_pixels = encoder_out.size(1)

        encoder_out = encoder_out.expand(k, num_pixels, encoder_dim)

        k_prev_words = torch.LongTensor(
            [[self.word_map['<start>']]] * k
        ).to(self.device)

        seqs = k_prev_words
        seqs_alpha = torch.ones(k, 1, enc_image_size, enc_image_size).to(self.device)
        top_k_scores = torch.zeros(k, 1).to(self.device)

        complete_seqs = []
        complete_seqs_alpha = []
        complete_seqs_scores = []

        step = 1
        h, c = self.decoder.init_hidden_state(encoder_out)

        while True:
            embeddings = self.decoder.embedding(k_prev_words).squeeze(1)

            awe, alpha = self.decoder.attention(encoder_out, h)
            alpha = alpha.view(-1, enc_image_size, enc_image_size)

            gate = self.decoder.sigmoid(self.decoder.f_beta(h))
            awe = gate * awe

            h, c = self.decoder.decode_step(
                torch.cat([embeddings, awe], dim=1),
                (h, c)
            )

            scores = self.decoder.fc(h)
            scores = F.log_softmax(scores, dim=1)

            scores = top_k_scores.expand_as(scores) + scores

            if step == 1:
                top_k_scores, top_k_words = scores[0].topk(k, 0, True, True)
            else:
                top_k_scores, top_k_words = scores.view(-1).topk(k, 0, True, True)

            prev_word_inds = top_k_words // self.vocab_size
            next_word_inds = top_k_words % self.vocab_size

            seqs = torch.cat([seqs[prev_word_inds], next_word_inds.unsqueeze(1)], dim=1)
            seqs_alpha = torch.cat(
                [seqs_alpha[prev_word_inds], alpha[prev_word_inds].unsqueeze(1)],
                dim=1
            )

            incomplete_inds = [
                ind for ind, next_word in enumerate(next_word_inds)
                if next_word != self.word_map['<end>']
            ]
            complete_inds = list(set(range(len(next_word_inds))) - set(incomplete_inds))

            if len(complete_inds) > 0:
                complete_seqs.extend(seqs[complete_inds].tolist())
                complete_seqs_alpha.extend(seqs_alpha[complete_inds].tolist())
                complete_seqs_scores.extend(top_k_scores[complete_inds])

            k -= len(complete_inds)

            if k == 0:
                break

            seqs = seqs[incomplete_inds]
            seqs_alpha = seqs_alpha[incomplete_inds]
            h = h[prev_word_inds[incomplete_inds]]
            c = c[prev_word_inds[incomplete_inds]]
            encoder_out = encoder_out[prev_word_inds[incomplete_inds]]
            top_k_scores = top_k_scores[incomplete_inds].unsqueeze(1)
            k_prev_words = next_word_inds[incomplete_inds].unsqueeze(1)

            if step > self.max_caption_length:
                break

            step += 1

        i = complete_seqs_scores.index(max(complete_seqs_scores))
        seq = complete_seqs[i]
        alphas = complete_seqs_alpha[i]

        return seq, torch.FloatTensor(alphas)
