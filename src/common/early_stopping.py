"""
Early stopping utilities for training.
"""

import torch
import numpy as np


class LossPCC_EarlyStopping_predsave:
    """Early stopping based on Loss and PCC metrics."""

    def __init__(
        self,
        patience=10,
        loss_tolerance=0.03,
        verbose=True,
        path='checkpoint.pt',
        pred_save_path='best_test_preds.npy'
    ):
        self.patience = patience
        self.loss_tolerance = loss_tolerance
        self.verbose = verbose
        self.path = path
        self.pred_save_path = pred_save_path

        self.counter = 0
        self.best_loss = float('inf')
        self.best_pcc = -1.0
        self.early_stop = False

        self.best_test_pcc = 0
        self.best_test_rmse = 0
        self.best_test_scc = 0

        self.best_test_pcc_inv = 0
        self.best_test_scc_inv = 0
        self.best_test_rmse_inv = 0

        self.best_test_pcc_all = 0
        self.best_test_scc_all = 0
        self.best_test_rmse_all = 0

        self.best_test_preds = None
        self.best_test_per_pro = None
        self.current_test_per_pro = None

    def update_test_metrics(
        self,
        test_pcc,
        test_scc,
        test_rmse,
        test_pcc_inv=0,
        test_scc_inv=0,
        test_rmse_inv=0,
        test_pcc_all=0,
        test_scc_all=0,
        test_rmse_all=0,
        test_preds=None,
        per_pro=None
    ):
        self.current_test_pcc = test_pcc
        self.current_test_scc = test_scc
        self.current_test_rmse = test_rmse

        self.current_test_pcc_inv = test_pcc_inv
        self.current_test_scc_inv = test_scc_inv
        self.current_test_rmse_inv = test_rmse_inv

        self.current_test_pcc_all = test_pcc_all
        self.current_test_scc_all = test_scc_all
        self.current_test_rmse_all = test_rmse_all

        self.current_test_preds = test_preds
        self.current_test_per_pro = per_pro

    def __call__(self, val_loss, val_pcc, val_scc, model):
        """Update early stopping state based on validation metrics."""

        improved = False

        if val_loss < self.best_loss:
            improved = True
            self.best_loss = val_loss
            self.best_pcc = val_pcc
            self.best_scc = val_scc
            self.counter = 0
            self.save_checkpoint(model)
            self._record_test_metrics()

            if self.verbose:
                self._print_msg("Loss improved", val_loss, val_pcc, val_scc)

        else:
            if val_loss <= self.best_loss * (1 + self.loss_tolerance):
                better = (
                    (val_pcc > self.best_pcc) or
                    (val_pcc == self.best_pcc and val_scc > self.best_scc)
                )

                if better:
                    improved = True
                    self.best_pcc = val_pcc
                    self.best_scc = val_scc
                    self.counter = 0
                    self.save_checkpoint(model)
                    self._record_test_metrics()

                    if self.verbose:
                        self._print_msg(
                            "Loss similar, PCC/SCC improved",
                            val_loss, val_pcc, val_scc
                        )

        if not improved:
            self.counter += 1
            if self.verbose:
                print(f"No improvement ({self.counter}/{self.patience})")

            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("Early stopping triggered.")

    def save_checkpoint(self, model):
        torch.save(model.state_dict(), self.path)

    def _record_test_metrics(self):
        self.best_test_pcc = self.current_test_pcc
        self.best_test_scc = self.current_test_scc
        self.best_test_rmse = self.current_test_rmse

        self.best_test_pcc_inv = self.current_test_pcc_inv
        self.best_test_scc_inv = self.current_test_scc_inv
        self.best_test_rmse_inv = self.current_test_rmse_inv

        self.best_test_pcc_all = self.current_test_pcc_all
        self.best_test_scc_all = self.current_test_scc_all
        self.best_test_rmse_all = self.current_test_rmse_all

        if self.current_test_preds is not None:
            self.best_test_preds = np.array(self.current_test_preds)
            np.save(self.pred_save_path, self.best_test_preds)
        if self.current_test_per_pro is not None:
            self.best_test_per_pro = self.current_test_per_pro

    def _print_msg(self, tag, val_loss, val_pcc, val_scc):
        print(
            f"{tag} → Save model | "
            f"Val Loss: {val_loss:.4f}, "
            f"Val PCC: {val_pcc:.4f}, Val SCC: {val_scc:.4f} | "
            f"Test PCC: {self.best_test_pcc:.4f}, Test SCC: {self.best_test_scc:.4f}, Test RMSE: {self.best_test_rmse:.4f} | "
            f"INV PCC: {self.best_test_pcc_inv:.4f}, INV SCC: {self.best_test_scc_inv:.4f}, INV RMSE: {self.best_test_rmse_inv:.4f} | "
            f"ALL PCC: {self.best_test_pcc_all:.4f}, ALL SCC: {self.best_test_scc_all:.4f}, ALL RMSE: {self.best_test_rmse_all:.4f}"
        )
        if self.best_test_per_pro is not None:
            print(self.best_test_per_pro)
        print('-----' * 20)


class LossPCC_EarlyStopping:
    """Early stopping based on Loss and PCC metrics (no pred save)."""

    def __init__(
        self,
        patience=10,
        loss_tolerance=0.03,
        verbose=True,
        path='checkpoint.pt'
    ):
        self.patience = patience
        self.loss_tolerance = loss_tolerance
        self.verbose = verbose
        self.path = path

        self.counter = 0
        self.best_loss = float('inf')
        self.best_pcc = -1.0
        self.early_stop = False

        self.best_test_pcc = 0
        self.best_test_rmse = 0
        self.best_test_pcc_inv = 0
        self.best_test_rmse_inv = 0
        self.best_test_pcc_all = 0
        self.best_test_rmse_all = 0

    def update_test_metrics(
        self,
        test_pcc,
        test_rmse,
        test_pcc_inv=0,
        test_rmse_inv=0,
        test_pcc_all=0,
        test_rmse_all=0
    ):
        self.current_test_pcc = test_pcc
        self.current_test_rmse = test_rmse
        self.current_test_pcc_inv = test_pcc_inv
        self.current_test_rmse_inv = test_rmse_inv
        self.current_test_pcc_all = test_pcc_all
        self.current_test_rmse_all = test_rmse_all

    def __call__(self, val_loss, val_pcc, model):
        """Update early stopping state based on validation metrics."""

        improved = False

        if val_loss < self.best_loss:
            improved = True
            self.best_loss = val_loss
            self.best_pcc = val_pcc
            self.counter = 0
            self.save_checkpoint(model)
            self._record_test_metrics()

            if self.verbose:
                print(
                    f"Loss improved → Save model | "
                    f"Val Loss: {val_loss:.4f}, Val PCC: {val_pcc:.4f}, "
                    f"Test PCC: {self.best_test_pcc:.4f}, Test RMSE: {self.best_test_rmse:.4f} "
                    f"Test PCC INV: {self.best_test_pcc_inv:.4f}, Test RMSE INV: {self.best_test_rmse_inv:.4f} "
                    f"Test PCC ALL: {self.best_test_pcc_all:.4f}, Test RMSE ALL: {self.best_test_rmse_all:.4f}"
                )

        else:
            if val_loss <= self.best_loss * (1 + self.loss_tolerance):
                if val_pcc > self.best_pcc:
                    improved = True
                    self.best_pcc = val_pcc
                    self.counter = 0
                    self.save_checkpoint(model)
                    self._record_test_metrics()

                    if self.verbose:
                        print(
                            f"Loss similar, PCC improved → Save model | "
                            f"Val Loss: {val_loss:.4f}, Val PCC: {val_pcc:.4f}, "
                            f"Test PCC: {self.best_test_pcc:.4f}, Test RMSE: {self.best_test_rmse:.4f} "
                            f"Test PCC INV: {self.best_test_pcc_inv:.4f}, Test RMSE INV: {self.best_test_rmse_inv:.4f} "
                            f"Test PCC ALL: {self.best_test_pcc_all:.4f}, Test RMSE ALL: {self.best_test_rmse_all:.4f}"
                        )

        if not improved:
            self.counter += 1
            if self.verbose:
                print(f"No improvement ({self.counter}/{self.patience})")

            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("Early stopping triggered.")

    def save_checkpoint(self, model):
        torch.save(model.state_dict(), self.path)

    def _record_test_metrics(self):
        self.best_test_pcc = self.current_test_pcc
        self.best_test_rmse = self.current_test_rmse
        self.best_test_pcc_inv = self.current_test_pcc_inv
        self.best_test_rmse_inv = self.current_test_rmse_inv
        self.best_test_pcc_all = self.current_test_pcc_all
        self.best_test_rmse_all = self.current_test_rmse_all


class LossACC_EarlyStopping:
    """Early stopping for classification tasks."""

    def __init__(self, patience=10, loss_tolerance=0.03, verbose=True, path='checkpoint.pt'):
        self.patience = patience
        self.loss_tolerance = loss_tolerance
        self.verbose = verbose
        self.path = path

        self.counter = 0
        self.best_loss = float('inf')
        self.best_acc = -1.0
        self.early_stop = False

        self.best_test_acc = 0
        self.best_test_precision = 0
        self.best_test_recall = 0
        self.best_test_f1 = 0

    def update_test_metrics(self, test_acc, test_precision, test_recall, test_f1):
        self.current_test_acc = test_acc
        self.current_test_precision = test_precision
        self.current_test_recall = test_recall
        self.current_test_f1 = test_f1

    def __call__(self, val_loss, val_acc, model):
        improved = False

        if val_loss < self.best_loss:
            improved = True
            self.best_loss = val_loss
            self.best_acc = val_acc
            self.counter = 0
            self.save_checkpoint(model)
            self._record_test_metrics()

            if self.verbose:
                print(
                    f"Loss improved → Save model | "
                    f"Val Loss: {val_loss:.4f}, Val ACC: {val_acc:.4f} | "
                    f"Test ACC: {self.best_test_acc:.4f}, "
                    f"P: {self.best_test_precision:.4f}, "
                    f"R: {self.best_test_recall:.4f}, "
                    f"F1: {self.best_test_f1:.4f}"
                )

        else:
            if val_loss <= self.best_loss * (1 + self.loss_tolerance):
                if val_acc > self.best_acc:
                    improved = True
                    self.best_acc = val_acc
                    self.counter = 0
                    self.save_checkpoint(model)
                    self._record_test_metrics()

                    if self.verbose:
                        print(
                            f"Loss similar, ACC improved → Save model | "
                            f"Val Loss: {val_loss:.4f}, Val ACC: {val_acc:.4f} | "
                            f"Test ACC: {self.best_test_acc:.4f}, "
                            f"P: {self.best_test_precision:.4f}, "
                            f"R: {self.best_test_recall:.4f}, "
                            f"F1: {self.best_test_f1:.4f}"
                        )

        if not improved:
            self.counter += 1
            if self.verbose:
                print(f"No improvement ({self.counter}/{self.patience})")

            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("Early stopping triggered.")

    def save_checkpoint(self, model):
        torch.save(model.state_dict(), self.path)

    def _record_test_metrics(self):
        self.best_test_acc = self.current_test_acc
        self.best_test_precision = self.current_test_precision
        self.best_test_recall = self.current_test_recall
        self.best_test_f1 = self.current_test_f1
