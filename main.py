"""
Main entry point for training image captioning model using LightningCLI.
"""
import torch
from pytorch_lightning.cli import LightningCLI

from src.data_modules import CaptionDataModule
from src.lightning_modules import ImageCaptioningLitModule

# Enable Tensor Cores for better performance on compatible GPUs
torch.set_float32_matmul_precision('high')


class ImageCaptioningCLI(LightningCLI):
    """
    Custom LightningCLI for image captioning.

    This CLI extends LightningCLI to handle the dependency between
    the LightningModule and LightningDataModule, specifically passing
    vocab_size and word_map from the datamodule to the model.
    """

    def before_fit(self) -> None:
        """
        Hook called before fit starts.

        Passes vocab_size and word_map from datamodule to model.
        """
        # Ensure datamodule is set up
        self.datamodule.setup('fit')

        # Pass vocab_size and word_map to model
        if self.model.vocab_size == 0:
            self.model.vocab_size = self.datamodule.vocab_size
        if self.model.word_map is None:
            self.model.word_map = self.datamodule.get_word_map()

    def before_validate(self) -> None:
        """
        Hook called before validation starts.

        Passes vocab_size and word_map from datamodule to model.
        """
        self.datamodule.setup('validate')

        if self.model.vocab_size == 0:
            self.model.vocab_size = self.datamodule.vocab_size
        if self.model.word_map is None:
            self.model.word_map = self.datamodule.get_word_map()

    def before_test(self) -> None:
        """
        Hook called before test starts.

        Passes vocab_size and word_map from datamodule to model.
        """
        self.datamodule.setup('test')

        if self.model.vocab_size == 0:
            self.model.vocab_size = self.datamodule.vocab_size
        if self.model.word_map is None:
            self.model.word_map = self.datamodule.get_word_map()


def main():
    """
    Main entry point.

    Usage:
        # Train with default config
        python main.py fit

        # Train with config file
        python main.py fit --config configs/config.yaml

        # Override specific parameters
        python main.py fit --config configs/config.yaml \
            --model.emb_dim=768 \
            --data.batch_size=64

        # Test a model
        python main.py test --config configs/config.yaml \
            --ckpt_path checkpoints/best.ckpt
    """
    cli = ImageCaptioningCLI(
        model_class=ImageCaptioningLitModule,
        datamodule_class=CaptionDataModule,
        save_config_kwargs={'overwrite': True},
    )


if __name__ == '__main__':
    # Pre-initialize CUDA context to avoid cuBLAS warnings
    # This must be done before any other CUDA operations
    if torch.cuda.is_available():
        torch.cuda.init()
        _ = torch.zeros(1, device='cuda')
        torch.cuda.synchronize()

    main()
