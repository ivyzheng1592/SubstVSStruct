"""Train, evaluate, and inspect the Audio T1 model."""
import torch
import torch.nn as nn
import torch.nn.functional as F

import hyper_params as hp


class Trainer:
    def __init__(self, seq2seq, recorder):
        # Store the model and recorder for one run.
        self.seq2seq = seq2seq.to(hp.device)
        self.recorder = recorder
        self.start_epoch = 0

        # Create the optimizer.
        self.optimizer = torch.optim.Adam(
            self.seq2seq.parameters(),
            lr=hp.learning_rate,
        )

    def compute_loss(self, output, spec, trg_txt, trg_aud):
        duration_loss = torch.zeros((), device=spec.device)

        # Remove the <SOS> token from output and target tensors.
        txt_dim = output.shape[2]
        output = output[1:].view(-1, txt_dim)
        # output = [(trg_len - 1) * batch_size, txt_dim]
        trg_txt = trg_txt[1:].view(-1)
        # trg_txt = [(trg_len - 1) * batch_size]

        # Detect padded frames in the target spectrogram.
        weight = torch.where(torch.eq(trg_aud, -100), 0.0, 1.0)
        rec_loss = F.l1_loss(spec, trg_aud, reduction="mean", weight=weight)
        pred_loss = F.cross_entropy(
            output,
            trg_txt,
            ignore_index=hp.special_tokens.index(hp.pad_token),
        )

        return rec_loss, pred_loss, duration_loss

    def run(self, train_dataloader, eval_dataloader, eval_record_type):
        if self.start_epoch == 0:
            # Save the untrained model.
            model_file = self.recorder.model_dir / (
                self.recorder.run_root + "_epoch-1_seq2seq.pth"
            )
            torch.save(self.seq2seq.state_dict(), model_file)
            print(f"Untrained model stored at {model_file}")

        # Train and evaluate at each epoch.
        for epoch in range(self.start_epoch, hp.n_epochs):
            train = self.train_one_epoch(
                train_dataloader,
                hp.text_teacher_forcing,
                hp.audio_teacher_forcing,
            )
            evaluation = self.evaluate_one_epoch(eval_dataloader)

            # Record predictions and prediction correctness.
            train_acc = self.recorder.record_pred(epoch, "train", *train[3:])
            eval_acc = self.recorder.record_pred(
                epoch,
                eval_record_type,
                *evaluation[3:],
            )
            # Record accuracy.
            self.recorder.record_acc(epoch, "train", train[0], train[1], train_acc)
            self.recorder.record_acc(
                epoch,
                eval_record_type,
                evaluation[0],
                evaluation[1],
                eval_acc,
            )

            print(
                f"Epoch {epoch} Train Reconstruction Task Loss: {train[0]:7.3f} "
                f"| Train Prediction Task Loss: {train[1]:7.3f} "
                f"| Train Duration Loss: {train[2]:7.3f} "
                f"| Train Prediction Acc: {train_acc:7.3f}"
            )
            print(
                f"Epoch {epoch} {eval_record_type.capitalize()} "
                f"Reconstruction Task Loss: {evaluation[0]:7.3f} "
                f"| {eval_record_type.capitalize()} Prediction Task Loss: "
                f"{evaluation[1]:7.3f} "
                f"| {eval_record_type.capitalize()} Duration Loss: "
                f"{evaluation[2]:7.3f} "
                f"| {eval_record_type.capitalize()} Prediction Acc: {eval_acc:7.3f}"
            )

            # Save the model at configured epochs.
            if epoch % hp.save_epochs == 0 or epoch == hp.n_epochs - 1:
                model_file = self.recorder.model_dir / (
                    self.recorder.run_root
                    + "_epoch"
                    + str(epoch)
                    + "_seq2seq.pth"
                )
                torch.save(self.seq2seq.state_dict(), model_file)
                print(f"Epoch {epoch} model trained and stored at {model_file}")

        self.recorder.save()
        print(
            f"Run {self.recorder.run_num} training loss, accuracy, and "
            "predicted results are saved"
        )

    def train_one_epoch(self, data_loader, txt_teacher_forcing, aud_teacher_forcing):
        self.seq2seq.train()  # Enable dropout in training.
        epoch_pred_loss = 0
        epoch_rec_loss = 0
        epoch_duration_loss = 0

        # Store text predictions.
        src_txts = []
        trg_txts = []
        pred_txts = []

        # Train in one batch.
        for i, input in enumerate(data_loader):
            src_txt, _, trg_txt, trg_aud = input
            # src_txt = [txt_src_len, batch_size]
            # trg_txt = [txt_trg_len, batch_size]
            # trg_aud = [batch_size, n_channels, n_freq, aud_trg_len]

            self.optimizer.zero_grad()  # Reset gradients at each iteration.
            output, pred, spec, _, _ = self.seq2seq(
                input,
                txt_teacher_forcing,
                aud_teacher_forcing,
            )
            # output = [txt_trg_len, batch_size, txt_output_dim]
            # pred = [txt_trg_len, batch_size]
            # spec = [batch_size, 1, aud_output_dim, aud_trg_len]

            # Record predictions.
            src_txts.append(src_txt)
            trg_txts.append(trg_txt)
            pred_txts.append(pred)

            rec_loss, pred_loss, duration_loss = self.compute_loss(
                output,
                spec,
                trg_txt,
                trg_aud,
            )
            batch_loss = rec_loss + pred_loss + duration_loss
            epoch_rec_loss += rec_loss.item()
            epoch_pred_loss += pred_loss.item()
            epoch_duration_loss += duration_loss.item()
            batch_loss.backward()  # Backpropagate loss.
            nn.utils.clip_grad_norm_(self.seq2seq.parameters(), max_norm=1.0)
            self.optimizer.step()  # Update the weights.

        # Average loss over all batches.
        epoch_rec_loss = epoch_rec_loss / len(data_loader)
        epoch_pred_loss = epoch_pred_loss / len(data_loader)
        epoch_duration_loss = epoch_duration_loss / len(data_loader)
        return (
            epoch_rec_loss,
            epoch_pred_loss,
            epoch_duration_loss,
            src_txts,
            trg_txts,
            pred_txts,
        )

    def evaluate_one_epoch(self, data_loader):
        self.seq2seq.eval()  # Disable dropout in evaluation.
        epoch_pred_loss = 0
        epoch_rec_loss = 0
        epoch_duration_loss = 0

        # Store text predictions.
        src_txts = []
        trg_txts = []
        pred_txts = []

        # Evaluate in one batch.
        with torch.no_grad():  # Disable gradient tracking.
            for i, input in enumerate(data_loader):
                src_txt, _, trg_txt, trg_aud = input
                # src_txt = [txt_src_len, batch_size]
                # trg_txt = [txt_trg_len, batch_size]
                # trg_aud = [batch_size, n_channels, n_freq, aud_trg_len]

                output, pred, spec, _, _ = self.seq2seq(input, 0, 0)
                # output = [txt_trg_len, batch_size, txt_output_dim]
                # pred = [txt_trg_len, batch_size]
                # spec = [batch_size, 1, aud_output_dim, aud_trg_len]

                # Record predictions.
                src_txts.append(src_txt)
                trg_txts.append(trg_txt)
                pred_txts.append(pred)

                rec_loss, pred_loss, duration_loss = self.compute_loss(
                    output,
                    spec,
                    trg_txt,
                    trg_aud,
                )
                epoch_rec_loss += rec_loss.item()
                epoch_pred_loss += pred_loss.item()
                epoch_duration_loss += duration_loss.item()

        # Average loss over all batches.
        epoch_rec_loss = epoch_rec_loss / len(data_loader)
        epoch_pred_loss = epoch_pred_loss / len(data_loader)
        epoch_duration_loss = epoch_duration_loss / len(data_loader)
        return (
            epoch_rec_loss,
            epoch_pred_loss,
            epoch_duration_loss,
            src_txts,
            trg_txts,
            pred_txts,
        )

    def inspect(self, dataloader, record_type):
        # Load the model saved at the final epoch.
        model_file = self.recorder.model_dir / (
            self.recorder.run_root
            + "_epoch"
            + str(hp.n_epochs - 1)
            + "_seq2seq.pth"
        )
        self.seq2seq.load_state_dict(torch.load(model_file, map_location=hp.device))
        evaluation = self.evaluate_one_epoch(dataloader)
        pred_acc = self.recorder.record_pred(
            hp.n_epochs - 1,
            record_type,
            *evaluation[3:],
        )
        self.recorder.record_acc(
            hp.n_epochs - 1,
            record_type,
            evaluation[0],
            evaluation[1],
            pred_acc,
        )
        self.recorder.save()
