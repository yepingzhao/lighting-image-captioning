from pytorch_lightning.callbacks import Callback


class MetricsLoggingCallback(Callback):
    def __init__(self):
        super().__init__()

    def on_validation_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        if 'val/bleu4' in metrics:
            print(f"\nValidation BLEU-4: {metrics['val/bleu4']:.4f}")
