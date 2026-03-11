"""
Inference callbacks for image captioning.

Provides hooks at various stages of the inference pipeline:
- on_inference_start: Before inference begins
- on_image_loaded: After image is loaded from disk
- on_image_preprocessed: After image preprocessing
- on_encode_start: Before encoding
- on_encode_end: After encoding
- on_decode_start: Before decoding starts
- on_decode_step: Each decode step (for attention visualization)
- on_decode_end: After decoding completes
- on_caption_generated: After final caption is generated
- on_inference_end: After inference completes
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Callable
import torch
from PIL import Image


class InferenceCallback(ABC):
    """
    Base class for inference callbacks.

    Subclass this and override the methods you need.
    All methods receive a context dict containing relevant information.
    """

    def on_inference_start(self, context: Dict[str, Any]) -> None:
        """
        Called at the start of inference.

        Context contains:
            - image_path: Path to input image
            - config: Inference configuration
        """
        pass

    def on_image_loaded(self, context: Dict[str, Any]) -> None:
        """
        Called after image is loaded from disk.

        Context contains:
            - image_path: Path to input image
            - pil_image: PIL Image object
            - raw_image: Raw numpy array of image
        """
        pass

    def on_image_preprocessed(self, context: Dict[str, Any]) -> None:
        """
        Called after image preprocessing.

        Context contains:
            - image_path: Path to input image
            - preprocessed_image: Preprocessed tensor ready for model
        """
        pass

    def on_encode_start(self, context: Dict[str, Any]) -> None:
        """
        Called before encoding starts.

        Context contains:
            - image_path: Path to input image
            - preprocessed_image: Input tensor for encoder
        """
        pass

    def on_encode_end(self, context: Dict[str, Any]) -> None:
        """
        Called after encoding completes.

        Context contains:
            - image_path: Path to input image
            - encoder_output: Encoder output tensor
            - encoder_features: Flattened features for decoder
        """
        pass

    def on_decode_start(self, context: Dict[str, Any]) -> None:
        """
        Called before decoding starts.

        Context contains:
            - image_path: Path to input image
            - encoder_output: Encoder output
            - beam_size: Beam search size
        """
        pass

    def on_decode_step(self, context: Dict[str, Any]) -> None:
        """
        Called at each decode step.

        Context contains:
            - step: Current step number
            - word_index: Current word index
            - word: Current word (if vocab available)
            - attention_weights: Attention weights tensor
            - hidden_state: Decoder hidden state
            - scores: Current beam scores
        """
        pass

    def on_decode_end(self, context: Dict[str, Any]) -> None:
        """
        Called after decoding completes.

        Context contains:
            - sequence: Generated word indices
            - attention_weights: All attention weights
            - score: Final beam score
        """
        pass

    def on_caption_generated(self, context: Dict[str, Any]) -> None:
        """
        Called after caption is generated.

        Context contains:
            - caption: Final caption string
            - tokens: List of word tokens
            - sequence: Word indices
            - attention_weights: Attention weights
        """
        pass

    def on_inference_end(self, context: Dict[str, Any]) -> None:
        """
        Called at the end of inference.

        Context contains:
            - caption: Final caption string
            - image_path: Path to input image
            - inference_time: Total inference time
        """
        pass


class CallbackRunner:
    """
    Manages and runs multiple callbacks.
    """

    def __init__(self, callbacks: Optional[List[InferenceCallback]] = None):
        """
        Initialize callback runner.

        Args:
            callbacks: List of callback instances
        """
        self.callbacks = callbacks or []

    def add_callback(self, callback: InferenceCallback) -> None:
        """Add a callback."""
        self.callbacks.append(callback)

    def remove_callback(self, callback: InferenceCallback) -> None:
        """Remove a callback."""
        if callback in self.callbacks:
            self.callbacks.remove(callback)

    def run(self, hook_name: str, context: Dict[str, Any]) -> None:
        """
        Run a specific hook on all callbacks.

        Args:
            hook_name: Name of the hook method to call
            context: Context dictionary to pass to callbacks
        """
        for callback in self.callbacks:
            hook_method = getattr(callback, hook_name, None)
            if hook_method is not None:
                hook_method(context)


# ============ Built-in Callbacks ============

class LoggingCallback(InferenceCallback):
    """
    Callback for logging inference progress.
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    def on_inference_start(self, context: Dict[str, Any]) -> None:
        if self.verbose:
            print(f"[Inference] Starting inference for: {context.get('image_path', 'unknown')}")

    def on_encode_end(self, context: Dict[str, Any]) -> None:
        if self.verbose:
            encoder_output = context.get('encoder_output')
            if encoder_output is not None:
                print(f"[Encoder] Output shape: {encoder_output.shape}")

    def on_caption_generated(self, context: Dict[str, Any]) -> None:
        caption = context.get('caption', '')
        print(f"\n[Caption] {caption}")


class TimingCallback(InferenceCallback):
    """
    Callback for measuring inference time at each stage.
    """

    def __init__(self):
        self.start_time = None
        self.encode_start_time = None
        self.decode_start_time = None
        self.timings = {}

    def on_inference_start(self, context: Dict[str, Any]) -> None:
        import time
        self.start_time = time.time()
        self.timings = {}

    def on_encode_start(self, context: Dict[str, Any]) -> None:
        import time
        self.encode_start_time = time.time()

    def on_encode_end(self, context: Dict[str, Any]) -> None:
        import time
        self.timings['encode'] = time.time() - self.encode_start_time

    def on_decode_start(self, context: Dict[str, Any]) -> None:
        import time
        self.decode_start_time = time.time()

    def on_decode_end(self, context: Dict[str, Any]) -> None:
        import time
        self.timings['decode'] = time.time() - self.decode_start_time

    def on_inference_end(self, context: Dict[str, Any]) -> None:
        import time
        self.timings['total'] = time.time() - self.start_time
        context['timings'] = self.timings.copy()
        print(f"\n[Timing] Encode: {self.timings.get('encode', 0):.3f}s, "
              f"Decode: {self.timings.get('decode', 0):.3f}s, "
              f"Total: {self.timings.get('total', 0):.3f}s")


class AttentionVisualizationCallback(InferenceCallback):
    """
    Callback for visualizing attention weights.
    """

    def __init__(
        self,
        output_dir: Optional[str] = None,
        smooth: bool = True,
        show: bool = True,
        save: bool = False
    ):
        """
        Initialize attention visualization callback.

        Args:
            output_dir: Directory to save visualizations
            smooth: Whether to smooth attention weights
            show: Whether to display the plot
            save: Whether to save the plot
        """
        self.output_dir = output_dir
        self.smooth = smooth
        self.show = show
        self.save = save
        self._attention_data = None

    def on_decode_end(self, context: Dict[str, Any]) -> None:
        self._attention_data = {
            'sequence': context.get('sequence', []),
            'attention_weights': context.get('attention_weights')
        }

    def on_inference_end(self, context: Dict[str, Any]) -> None:
        if self._attention_data is None:
            return

        try:
            self._visualize_attention(
                context.get('image_path'),
                self._attention_data['sequence'],
                self._attention_data['attention_weights'],
                context.get('rev_word_map', {}),
                context.get('word_map', {})
            )
        except ImportError as e:
            print(f"[Warning] Cannot visualize attention: {e}")

    def _visualize_attention(
        self,
        image_path: str,
        sequence: List[int],
        attention_weights: torch.Tensor,
        rev_word_map: Dict[int, str],
        word_map: Dict[str, int]
    ) -> None:
        """Visualize attention weights for each word."""
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        import numpy as np

        try:
            import skimage.transform
        except ImportError:
            print("[Warning] scikit-image required for attention smoothing")
            return

        image = Image.open(image_path)
        image = image.resize([14 * 24, 14 * 24], Image.LANCZOS)

        # Get words, excluding special tokens
        words = []
        for ind in sequence:
            if ind not in {word_map.get('<start>', -1),
                          word_map.get('<end>', -1),
                          word_map.get('<pad>', -1)}:
                words.append(rev_word_map.get(ind, '<unk>'))

        if not words:
            return

        num_words = min(len(words), 50)
        cols = 5
        rows = int(np.ceil(num_words / cols))

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
        if rows == 1:
            axes = [axes]
        axes = [ax for row in axes for ax in (row if isinstance(row, list) else [row])]

        for t in range(num_words):
            ax = axes[t]
            ax.text(0, 1, words[t], color='black', backgroundcolor='white', fontsize=12)
            ax.imshow(image)

            if attention_weights is not None and t < len(attention_weights):
                alpha = attention_weights[t]
                if isinstance(alpha, torch.Tensor):
                    alpha = alpha.cpu().numpy()

                if self.smooth:
                    alpha = skimage.transform.pyramid_expand(alpha, upscale=24, sigma=8)
                else:
                    alpha = skimage.transform.resize(alpha, [14 * 24, 14 * 24])

                ax.imshow(alpha, alpha=0.8, cmap='Greys_r')

            ax.axis('off')

        # Hide unused subplots
        for t in range(num_words, len(axes)):
            axes[t].axis('off')

        plt.tight_layout()

        if self.save and self.output_dir:
            import os
            os.makedirs(self.output_dir, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            output_path = os.path.join(self.output_dir, f"{base_name}_attention.png")
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"[Saved] Attention visualization: {output_path}")

        if self.show:
            plt.show()
        else:
            plt.close()


class SaveCaptionCallback(InferenceCallback):
    """
    Callback for saving generated captions to file.
    """

    def __init__(self, output_file: str, append: bool = True):
        """
        Initialize save caption callback.

        Args:
            output_file: Path to output file
            append: Whether to append to existing file
        """
        self.output_file = output_file
        self.append = append

    def on_inference_end(self, context: Dict[str, Any]) -> None:
        import os
        import json

        mode = 'a' if self.append else 'w'
        os.makedirs(os.path.dirname(self.output_file) or '.', exist_ok=True)

        result = {
            'image_path': context.get('image_path'),
            'caption': context.get('caption'),
            'tokens': context.get('tokens', [])
        }

        with open(self.output_file, mode) as f:
            f.write(json.dumps(result) + '\n')


class ProgressCallback(InferenceCallback):
    """
    Callback for showing progress during beam search decoding.
    """

    def __init__(self, show_scores: bool = True):
        self.show_scores = show_scores

    def on_decode_step(self, context: Dict[str, Any]) -> None:
        step = context.get('step', 0)
        word = context.get('word', '')

        if word and word not in ['<start>', '<end>', '<pad>']:
            msg = f"\r[Decoding] Step {step}: {word}"
            if self.show_scores and context.get('scores') is not None:
                scores = context['scores']
                if len(scores) > 0:
                    msg += f" (score: {scores[0]:.2f})"
            print(msg, end='', flush=True)

    def on_decode_end(self, context: Dict[str, Any]) -> None:
        print()  # New line after progress
