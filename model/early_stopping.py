from pathlib import Path

import torch


class EarlyStopping:
    """Stop training after validation loss stops improving."""

    def __init__(
        self,
        patience=7,
        verbose=False,
        delta=0,
        path="checkpoint.pt",
        trace_func=print,
    ):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = float("inf")
        self.delta = delta
        self.path = path
        self.trace_func = trace_func

    def __call__(self, val_loss, model):
        score = round(-val_loss, 5)

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score <= self.best_score + self.delta:
            self.counter += 1
            self.trace_func(
                f"EarlyStopping counter: {self.counter} out of {self.patience}"
            )
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        """Save the model after validation loss decreases."""
        if self.verbose:
            self.trace_func(
                "Validation loss decreased "
                f"({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model ..."
            )
        path = Path(self.path)
        temporary = path.with_name(f".{path.name}.tmp")
        torch.save(model.state_dict(), temporary)
        temporary.replace(path)
        self.val_loss_min = val_loss
