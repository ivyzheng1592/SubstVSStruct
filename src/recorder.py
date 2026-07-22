"""Record metrics and predictions for one condition and run."""
from pathlib import Path

import pandas as pd

import hyper_params as hp


class Recorder:
    def __init__(self, dataset, trial_num, condition, run_num):
        # Store the core run metadata.
        self.dataset = dataset
        self.trial_num = trial_num
        self.condition = condition
        self.run_num = run_num
        self.ur_alphabet = dataset.ur_alphabet
        self.sr_alphabet = dataset.sr_alphabet

        # Create the accuracy recorder store.
        self.acc_store = {
            "trial_num": [], "condition": [], "run_num": [], "epoch": [],
            "record_type": [], "rec_loss": [], "pred_loss": [], "pred_acc": [],
        }

        # Create the prediction recorder store.
        self.pred_store = {
            "trial_num": [], "condition": [], "run_num": [], "epoch": [],
            "record_type": [], "ur": [], "sr": [], "pred_sr": [],
        }

        # Build the result files and directories for this run.
        self.run_root = "_".join([condition, "run" + str(run_num)])
        self.output_dir = Path("output") / trial_num / condition / ("run" + str(run_num))
        self.acc_file = self.output_dir / (self.run_root + "_acc.csv")
        self.pred_file = self.output_dir / (self.run_root + "_pred.csv")
        self.model_dir = self.output_dir / "model_files"
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def _append_base_fields(self, store, epoch, record_type):
        # Add the shared run metadata fields to one recorder store.
        store["trial_num"].append(self.trial_num)
        store["condition"].append(self.condition)
        store["run_num"].append(self.run_num)
        store["epoch"].append(epoch)
        store["record_type"].append(record_type)

    def tensor2string(self, ur, sr, pred_sr):
        # Convert tensors to vectors and vectors to strings.
        return (
            self.ur_alphabet.vec2word(ur.cpu().numpy()),
            self.sr_alphabet.vec2word(sr.cpu().numpy()),
            self.sr_alphabet.vec2word(pred_sr.cpu().numpy()),
        )

    def record_acc(self, epoch, record_type, rec_loss, pred_loss, pred_acc):
        # Add current accuracy data to the accuracy data storage.
        self._append_base_fields(self.acc_store, epoch, record_type)
        self.acc_store["rec_loss"].append(rec_loss)
        self.acc_store["pred_loss"].append(pred_loss)
        self.acc_store["pred_acc"].append(pred_acc)

    def record_pred(self, epoch, record_type, src, trg, pred_trg):
        epoch_correct = []

        # Record every prediction in every batch.
        for i in range(len(src)):
            for j in range(hp.batch_size):
                ur_string, sr_string, pred_sr_string = self.tensor2string(
                    src[i][:, j], trg[i][:, j], pred_trg[i][:, j]
                )
                epoch_correct.append(int(sr_string == pred_sr_string))
                self._append_base_fields(self.pred_store, epoch, record_type)
                self.pred_store["ur"].append(ur_string)
                self.pred_store["sr"].append(sr_string)
                self.pred_store["pred_sr"].append(pred_sr_string)
        if not epoch_correct:
            raise RuntimeError(f"No predictions recorded for epoch {epoch} ({record_type})")
        return sum(epoch_correct) / len(epoch_correct)

    def save(self):
        # Save accuracy and prediction stores to CSV files.
        self.output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.acc_store).to_csv(self.acc_file, index=False)
        pd.DataFrame(self.pred_store).to_csv(self.pred_file, index=False)
