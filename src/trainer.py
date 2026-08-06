"""Train, evaluate, and inspect for one run."""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm

import hyper_params as hp
import utils


class Trainer:
    def __init__(self, seq2seq, recorder):
        # Store the model and recorder for one run.
        self.seq2seq = seq2seq.to(hp.device)
        self.recorder = recorder

        # Create the optimizer.
        self.optimizer = torch.optim.Adam(
            self.seq2seq.parameters(),
            lr=hp.learning_rate,
        )

    def compute_loss(self, output, spec, trg_txt, trg_aud):
        # Remove the <SOS> token from output and target tensors.
        output = output[1:].view(-1, output.shape[2])
        # output = [(trg_len - 1) * batch_size, txt_dim]
        trg_txt = trg_txt[1:].view(-1)
        # trg_txt = [(trg_len - 1) * batch_size]
        pred_loss = F.cross_entropy(
            output,
            trg_txt,
            ignore_index=hp.special_tokens.index(hp.pad_token),
        )

        # Detect padded frames in the target spectrogram.
        weight = torch.where(torch.eq(trg_aud, -100), 0.0, 1.0)
        rec_loss = F.l1_loss(spec, trg_aud, reduction="mean", weight=weight)

        return rec_loss, pred_loss

    def run(self, train_dataloader, eval_dataloader, eval_record_type):
        # Save the untrained model.
        model_file = self.recorder.model_dir / (
            self.recorder.run_root + "_epoch-1_seq2seq.pth"
        )
        torch.save(self.seq2seq.state_dict(), model_file)
        print(f"Untrained model stored at {model_file}")

        # Train and evaluate at each epoch.
        for epoch in tqdm.tqdm(range(hp.n_epochs)):
            train_rec_loss, train_pred_loss, train_src, train_trg, train_pred = (
                self.train_one_epoch(
                    train_dataloader,
                    hp.text_teacher_forcing,
                    hp.audio_teacher_forcing,
                )
            )
            eval_rec_loss, eval_pred_loss, eval_src, eval_trg, eval_pred = (
                self.evaluate_one_epoch(eval_dataloader)
            )
            if hp.is_variant:
                forced_src, forced_grammatical, forced_foil, forced_prob = (
                    self.evaluate_forced_choice(eval_dataloader)
                )

            # Record predictions and prediction correctness.
            train_acc = self.recorder.record_pred(
                epoch,
                "train",
                train_src,
                train_trg,
                train_pred,
            )
            eval_acc = self.recorder.record_pred(
                epoch,
                eval_record_type,
                eval_src,
                eval_trg,
                eval_pred,
            )
            # Record accuracy.
            self.recorder.record_acc(
                epoch,
                "train",
                train_rec_loss,
                train_pred_loss,
                train_acc,
            )
            self.recorder.record_acc(
                epoch,
                eval_record_type,
                eval_rec_loss,
                eval_pred_loss,
                eval_acc,
            )
            if hp.is_variant:
                self.recorder.record_forced_choice(
                    epoch,
                    eval_record_type,
                    forced_src,
                    forced_grammatical,
                    forced_foil,
                    forced_prob,
                )

            print(
                f"Epoch {epoch} Train Reconstruction Task Loss: {train_rec_loss:7.3f} "
                f"| Train Prediction Task Loss: {train_pred_loss:7.3f} "
                f"| Train Prediction Acc: {train_acc:7.3f}"
            )
            print(
                f"Epoch {epoch} {eval_record_type.capitalize()} "
                f"Reconstruction Task Loss: {eval_rec_loss:7.3f} "
                f"| {eval_record_type.capitalize()} Prediction Task Loss: "
                f"{eval_pred_loss:7.3f} "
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

        utils.plot_acc(self.recorder.acc_store, self.recorder.acc_plot)
        self.recorder.save()
        print(
            f"Run {self.recorder.run_num} training loss, accuracy, and "
            "predicted results are saved"
        )

    def train_one_epoch(self, data_loader, txt_teacher_forcing, aud_teacher_forcing):
        self.seq2seq.train()  # Enable dropout in training.
        epoch_pred_loss = 0
        epoch_rec_loss = 0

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

            rec_loss, pred_loss = self.compute_loss(
                output,
                spec,
                trg_txt,
                trg_aud,
            )
            batch_loss = rec_loss + pred_loss
            epoch_rec_loss += rec_loss.item()
            epoch_pred_loss += pred_loss.item()
            batch_loss.backward()  # Backpropagate loss.
            nn.utils.clip_grad_norm_(self.seq2seq.parameters(), max_norm=1.0)
            self.optimizer.step()  # Update the weights.

        # Average loss over all batches.
        epoch_rec_loss = epoch_rec_loss / len(data_loader)
        epoch_pred_loss = epoch_pred_loss / len(data_loader)
        return (
            epoch_rec_loss,
            epoch_pred_loss,
            src_txts,
            trg_txts,
            pred_txts,
        )

    def evaluate_one_epoch(self, data_loader):
        self.seq2seq.eval()  # Disable dropout in evaluation.
        epoch_pred_loss = 0
        epoch_rec_loss = 0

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

                rec_loss, pred_loss = self.compute_loss(
                    output,
                    spec,
                    trg_txt,
                    trg_aud,
                )
                epoch_rec_loss += rec_loss.item()
                epoch_pred_loss += pred_loss.item()

        # Average loss over all batches.
        epoch_rec_loss = epoch_rec_loss / len(data_loader)
        epoch_pred_loss = epoch_pred_loss / len(data_loader)
        return (
            epoch_rec_loss,
            epoch_pred_loss,
            src_txts,
            trg_txts,
            pred_txts,
        )

    def evaluate_forced_choice(self, data_loader):
        # Evaluate forced-choice probabilities in one evaluation epoch.
        self.seq2seq.eval()
        src_txts = []
        grammatical_srs = []
        foil_srs = []
        probabilities = []

        # Map each UR form to its grammatical and foil forms.
        candidate_forms = {
            ur_string: (grammatical_sr_string, foil_sr_string)
            for ur_string, grammatical_sr_string, foil_sr_string in zip(
                self.recorder.dataset.annotations["ur_string"],
                self.recorder.dataset.annotations["grammatical_sr_string"],
                self.recorder.dataset.annotations["foil_sr_string"],
            )
        }

        with torch.no_grad():
            for input in data_loader:
                src_txt, _, _, _ = input
                output, _, _, _, _ = self.seq2seq(input, 0, 0)
                batch_probabilities = torch.empty(
                    hp.batch_size,
                    2,
                    device=output.device,
                    dtype=output.dtype,
                )
                grammatical_strings = []
                foil_strings = []

                # Score grammatical and foil forms for every batch item.
                for batch_index in range(hp.batch_size):
                    source = src_txt[:, batch_index].cpu().numpy()
                    _, ur_string = self.recorder.ur_alphabet.vec2word(source)
                    grammatical_string, foil_string = candidate_forms[ur_string]
                    grammatical_strings.append(grammatical_string)
                    foil_strings.append(foil_string)

                    grammatical_vector = self.recorder.sr_alphabet.word2vec(
                        grammatical_string
                    )
                    foil_vector = self.recorder.sr_alphabet.word2vec(foil_string)
                    grammatical_indices = torch.tensor(
                        grammatical_vector[1:],
                        device=output.device,
                    )
                    foil_indices = torch.tensor(
                        foil_vector[1:],
                        device=output.device,
                    )

                    # Locate the target token that differs between the forms.
                    target_index = torch.nonzero(
                        grammatical_indices != foil_indices,
                        as_tuple=False,
                    ).squeeze(1)[0]
                    target_position = target_index + 1
                    decoder_log_probs = torch.log_softmax(
                        output[target_position, batch_index],
                        dim=0,
                    )

                    # Store grammatical and foil scores at the target token.
                    batch_probabilities[batch_index, 0] = decoder_log_probs[
                        grammatical_indices[target_index]
                    ]
                    batch_probabilities[batch_index, 1] = decoder_log_probs[
                        foil_indices[target_index]
                    ]

                # Normalize the two candidate scores for every batch item.
                batch_probabilities = torch.softmax(batch_probabilities, dim=1)
                src_txts.append(src_txt)
                grammatical_srs.append(grammatical_strings)
                foil_srs.append(foil_strings)
                probabilities.append(batch_probabilities)

        return src_txts, grammatical_srs, foil_srs, probabilities

    def evaluate_attention(self, dataloader, eval_epoch=hp.n_epochs - 1):
        # Load one saved model and one evaluation batch.
        input = next(iter(dataloader))
        model_file = self.recorder.model_dir / (
            self.recorder.run_root
            + "_epoch"
            + str(eval_epoch)
            + "_seq2seq.pth"
        )
        self.seq2seq.load_state_dict(torch.load(model_file, map_location=hp.device))
        self.seq2seq.eval()

        # Generate predictions and attention weights.
        with torch.no_grad():
            _, pred, spec, txt_atts, aud_atts = self.seq2seq(input, 0, 0)
            src_txt, src_aud, trg_txt, _ = input

            for i in range(hp.batch_size):
                ur_txt = src_txt[:, i]
                sr_txt = trg_txt[:, i]
                pred_sr_txt = pred[:, i]
                ur_string, _, pred_sr_string = self.recorder.tensor2string(
                    ur_txt,
                    sr_txt,
                    pred_sr_txt,
                )
                _, _, pred_sr_list = self.recorder.tensor2list(
                    ur_txt,
                    sr_txt,
                    pred_sr_txt,
                )

                # Select source, prediction, and attention tensors.
                ur_spec = src_aud[i, 0]
                pred_sr_spec = spec[i, 0]
                txt_att = txt_atts[:, i, :]
                aud_att = aud_atts[:, i, :]

                # Remove padded source frames.
                non_zeros = self.recorder.dataset.remove_padding(ur_spec)
                ur_spec = ur_spec[:, non_zeros]
                pred_sr_spec = pred_sr_spec[:, non_zeros]
                txt_att = txt_att[:, non_zeros]
                aud_att = aud_att[non_zeros, :][:, non_zeros]

                # Build attention plot paths.
                root = (
                    self.recorder.run_root
                    + "_epoch"
                    + str(eval_epoch)
                    + "_"
                    + ur_string
                    + "_"
                    + pred_sr_string
                )
                txt_att_plot = self.recorder.att_plot_dir / (root + "_txt.png")
                aud_att_plot = self.recorder.att_plot_dir / (root + "_aud.png")
                utils.plot_att(
                    ur_spec,
                    pred_sr_list,
                    pred_sr_spec,
                    txt_att,
                    aud_att,
                    txt_att_plot,
                    aud_att_plot,
                )
        print(f"Run {self.recorder.run_num} attention plots are saved for investigation")

    def evaluate_embedding(self):
        # Collect embeddings from every saved model.
        phone_spaces = {}
        for model_file in sorted(self.recorder.model_dir.glob("*_seq2seq.pth")):
            self.seq2seq.load_state_dict(torch.load(model_file, map_location=hp.device))
            embed = self.seq2seq.decoder.embedding.weight
            phone_space = self.recorder.dataset.sr_alphabet.embed2fea(embed)
            phone_spaces[model_file.name] = phone_space

            embed_plot = self.recorder.embed_plot_dir / (
                model_file.name.replace("_seq2seq.pth", "_embed.png")
            )
            embed_file = self.recorder.embed_plot_dir / (
                model_file.name.replace("_seq2seq.pth", "_embed.csv")
            )
            utils.plot_embed(phone_space, hp.vowels, embed_plot)
            utils.save_to_file(phone_space, embed_file)

        utils.plot_embed_updated(phone_spaces, hp.vowels, self.recorder.embed_plot)
        print(f"Run {self.recorder.run_num} embedding plots and files are saved for investigation")

    def evaluate_audio_embedding(self, dataloader, eval_epoch=hp.n_epochs - 1):
        # Load the saved model used for audio embedding inspection.
        model_file = self.recorder.model_dir / (
            self.recorder.run_root
            + "_epoch"
            + str(eval_epoch)
            + "_seq2seq.pth"
        )
        self.seq2seq.load_state_dict(torch.load(model_file, map_location=hp.device))
        self.seq2seq.eval()
        textgrid_dir = Path(hp.textgrid_dir)

        # Record vowel embeddings from every evaluation item.
        with torch.no_grad():
            for i, input in enumerate(dataloader):
                src_txt, src_aud, trg_txt, trg_aud = input
                _, pred_txt, pred_spec, _, _ = self.seq2seq(input, 0, 0)
                for j in range(hp.batch_size):
                    ur_string, sr_string, _ = self.recorder.tensor2string(
                        src_txt[:, j],
                        trg_txt[:, j],
                        pred_txt[:, j],
                    )
                    src_textgrid = textgrid_dir / (ur_string + ".TextGrid")
                    trg_textgrid = textgrid_dir / (sr_string + ".TextGrid")
                    item_index = i * hp.batch_size + j
                    self.recorder.record_audio_embedding(
                        "source",
                        src_aud[j, 0],
                        src_textgrid,
                        ur_string,
                        item_index,
                    )
                    self.recorder.record_audio_embedding(
                        "target",
                        trg_aud[j, 0],
                        trg_textgrid,
                        sr_string,
                        item_index,
                    )
                    self.recorder.record_audio_embedding(
                        "pred",
                        pred_spec[j, 0],
                        trg_textgrid,
                        sr_string,
                        item_index,
                    )

        # Save audio embeddings and vowel distances.
        self.recorder.record_vowel_distance()
        utils.save_to_file(self.recorder.aud_embed_store, self.recorder.aud_embed_file)
        utils.save_to_file(
            self.recorder.aud_vowel_distance_store,
            self.recorder.aud_vowel_distance_file,
        )

        # Plot audio embeddings and vowel distances.
        static_count = utils.plot_aud_embed(
            self.recorder.aud_embed_store,
            self.recorder.pred_embed_plot,
        )
        embed_count = utils.plot_aud_embed_updated(
            self.recorder.aud_embed_store,
            self.recorder.aud_embed_plot,
        )
        distance_count = utils.plot_aud_vowel_distance(
            self.recorder.aud_vowel_distance_store,
            self.recorder.aud_vowel_distance_plot,
        )
        print(
            f"Run {self.recorder.run_num} source, target, and predicted audio "
            "embedding plots are saved "
            f"({static_count} static; {embed_count} interactive; "
            f"{distance_count} distance)"
        )
