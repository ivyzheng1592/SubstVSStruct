"""Record metrics, predictions, and inspection data for one run."""
from pathlib import Path
import re

import numpy as np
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
            "v1_error": [], "v2_error": [], "sr_v1": [], "sr_v2": [],
            "pred_sr_v1": [], "pred_sr_v2": [],
        }

        # Create the forced-choice recorder store.
        self.forced_choice_store = {
            "trial_num": [], "condition": [], "run_num": [], "epoch": [],
            "record_type": [], "ur": [], "grammatical_sr": [],
            "foil_sr": [], "grammatical_prob": [], "foil_prob": [],
            "choice": [],
        }

        # Create the audio embedding stores.
        self.aud_embed_store = {
            "spectrogram_type": [], "item_index": [], "word_ref": [],
            "vowel_index": [], "vowel_label": [],
        }
        for mel_index in range(dataset.n_mels):
            self.aud_embed_store[f"mel_{mel_index}"] = []
        self.aud_vowel_distance_store = {
            "spectrogram_type": [], "item_index": [], "word_ref": [],
            "first_vowel": [], "second_vowel": [], "vowel_pair": [],
            "euclidean": [], "cosine": [],
        }

        # Build trial output paths.
        self.run_root = "_".join([condition, "run" + str(run_num)])
        self.output_dir = Path("output") / trial_num
        self.acc_file = self.output_dir / "acc.csv"
        self.pred_file = self.output_dir / "pred.csv"
        self.forced_choice_file = self.output_dir / "forced_choice.csv"
        self.model_dir = self.output_dir / "model_files" / (
            self.run_root + "_model_files"
        )
        self.acc_plot_dir = self.output_dir / "accuracy_plots"
        self.att_plot_dir = self.output_dir / "attention_plots" / (
            self.run_root + "_att_plots"
        )
        self.embed_plot_dir = self.output_dir / "embedding_plots"
        self.audio_embed_dir = self.output_dir / "audio_embedding_plots"
        for directory in (
            self.model_dir,
            self.acc_plot_dir,
            self.att_plot_dir,
            self.embed_plot_dir,
            self.audio_embed_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        # Build inspection output files.
        self.acc_plot = self.acc_plot_dir / (self.run_root + "_acc_plot.png")
        self.embed_plot = self.embed_plot_dir / (self.run_root + "_embed.html")
        self.aud_embed_file = self.audio_embed_dir / (self.run_root + "_aud_embed.csv")
        self.aud_vowel_distance_file = self.audio_embed_dir / (
            self.run_root + "_aud_vowel_distance.csv"
        )
        self.pred_embed_plot = self.audio_embed_dir / (self.run_root + "_pred_embed.png")
        self.aud_embed_plot = self.audio_embed_dir / (self.run_root + "_aud_embed.html")
        self.aud_vowel_distance_plot = self.audio_embed_dir / (
            self.run_root + "_aud_vowel_distance.html"
        )

    def _append_base_fields(self, store, epoch, record_type):
        # Add shared run metadata to one recorder store.
        store["trial_num"].append(self.trial_num)
        store["condition"].append(self.condition)
        store["run_num"].append(self.run_num)
        store["epoch"].append(epoch)
        store["record_type"].append(record_type)

    def tensor2list(self, ur, sr, pred_sr):
        # Convert tensors to symbol lists.
        ur_vector = ur.cpu().numpy()
        sr_vector = sr.cpu().numpy()
        pred_sr_vector = pred_sr.cpu().numpy()

        ur_list, _ = self.ur_alphabet.vec2word(ur_vector)
        sr_list, _ = self.sr_alphabet.vec2word(sr_vector)
        pred_sr_list, _ = self.sr_alphabet.vec2word(pred_sr_vector)
        return ur_list, sr_list, pred_sr_list

    def tensor2string(self, ur, sr, pred_sr):
        # Convert tensors to strings.
        ur_vector = ur.cpu().numpy()
        sr_vector = sr.cpu().numpy()
        pred_sr_vector = pred_sr.cpu().numpy()

        _, ur_string = self.ur_alphabet.vec2word(ur_vector)
        _, sr_string = self.sr_alphabet.vec2word(sr_vector)
        _, pred_sr_string = self.sr_alphabet.vec2word(pred_sr_vector)
        return ur_string, sr_string, pred_sr_string

    def tensor2syll(self, ur, sr, pred_sr):
        # Convert tensors to symbol lists.
        ur_list, sr_list, pred_sr_list = self.tensor2list(ur, sr, pred_sr)

        # Decompose symbol lists into syllables.
        ur_sylls = self.decompose_stimuli(ur_list)
        sr_sylls = self.decompose_stimuli(sr_list)
        pred_sr_sylls = self.decompose_stimuli(pred_sr_list)

        return ur_sylls, sr_sylls, pred_sr_sylls

    def decompose_stimuli(self, word_list):
        # Copy the input tokens before removing boundary markers.
        word_copy = word_list.copy()

        # Remove the leading SOS token.
        if word_copy and word_copy[0] == hp.sos_token:
            word_copy.pop(0)
        # Remove trailing PAD tokens.
        while word_copy and word_copy[-1] == hp.pad_token:
            word_copy.pop()
        # Remove trailing EOS tokens.
        while word_copy and word_copy[-1] == hp.eos_token:
            word_copy.pop()

        sylls = []
        pos = 0

        # Parse the word from left to right into syllables.
        while pos < len(word_copy):
            syll = [None, None, None]

            # Read an optional onset consonant.
            if word_copy[pos] in hp.onsets:
                syll[0] = word_copy[pos]
                pos += 1

            # Read the vowel slot.
            if pos >= len(word_copy) or word_copy[pos] not in hp.vowels:
                return [False, False, False]
            syll[1] = word_copy[pos]
            pos += 1

            # Read or validate the coda slot.
            vowel_class = hp.vowel_classes[syll[1]]
            if vowel_class == "lax":
                # Read the required coda after a lax vowel.
                if pos >= len(word_copy) or word_copy[pos] not in hp.codas:
                    return [False, False, False]
                syll[2] = word_copy[pos]
                pos += 1
            else:
                # Reject a coda after a tense vowel.
                if (
                    pos < len(word_copy)
                    and word_copy[pos] in hp.codas
                    and word_copy[pos] not in hp.onsets
                ):
                    return [False, False, False]

            sylls.append(syll)

        # Convert parsed syllables into onset-vowel-coda template bits.
        bits = []
        for onset, vowel, coda in sylls:
            bits.append(
                ("1" if onset else "0")
                + "1"
                + ("1" if coda else "0")
            )
        if "-".join(bits) not in hp.word_struct:
            return [False, False, False]

        return sylls

    def record_acc(self, epoch, record_type, rec_loss, pred_loss, pred_acc):
        # Add current accuracy data to the accuracy store.
        self._append_base_fields(self.acc_store, epoch, record_type)
        self.acc_store["rec_loss"].append(rec_loss)
        self.acc_store["pred_loss"].append(pred_loss)
        self.acc_store["pred_acc"].append(pred_acc)

    def record_pred(self, epoch, record_type, src, trg, pred_trg):
        # Record every prediction in every batch.
        epoch_correct = []
        for i in range(len(src)):
            for j in range(hp.batch_size):
                ur_string, sr_string, pred_sr_string = self.tensor2string(
                    src[i][:, j], trg[i][:, j], pred_trg[i][:, j]
                )
                _, sr_sylls, pred_sr_sylls = self.tensor2syll(
                    src[i][:, j],
                    trg[i][:, j],
                    pred_trg[i][:, j],
                )

                # Record prediction correctness.
                if sr_string == pred_sr_string:
                    epoch_correct.append(1)
                    continue
                epoch_correct.append(0)

                # Skip predictions without legal syllable structures.
                if pred_sr_sylls == [False, False, False]:
                    continue

                # Extract target and predicted onset-vowel-coda slots.
                syll_count = len(sr_sylls)
                sr_onsets = [syll[0] for syll in sr_sylls]
                sr_vowels = [syll[1] for syll in sr_sylls]
                sr_codas = [syll[2] for syll in sr_sylls]
                pred_onsets = [syll[0] for syll in pred_sr_sylls]
                pred_vowels = [syll[1] for syll in pred_sr_sylls]
                pred_codas = [syll[2] for syll in pred_sr_sylls]

                # Skip predictions with onset or coda errors.
                if any(
                    sr_onsets[index] != pred_onsets[index]
                    or sr_codas[index] != pred_codas[index]
                    for index in range(syll_count)
                ):
                    continue

                self._append_base_fields(self.pred_store, epoch, record_type)
                self.pred_store["ur"].append(ur_string)
                self.pred_store["sr"].append(sr_string)
                self.pred_store["pred_sr"].append(pred_sr_string)

                sr_v1, sr_v2 = sr_vowels
                pred_sr_v1, pred_sr_v2 = pred_vowels

                # Record vowel-specific prediction errors.
                self.pred_store["v1_error"].append(int(sr_v1 != pred_sr_v1))
                self.pred_store["v2_error"].append(int(sr_v2 != pred_sr_v2))
                self.pred_store["sr_v1"].append(sr_v1)
                self.pred_store["sr_v2"].append(sr_v2)
                self.pred_store["pred_sr_v1"].append(pred_sr_v1)
                self.pred_store["pred_sr_v2"].append(pred_sr_v2)
        if not epoch_correct:
            raise RuntimeError(
                f"No predictions were evaluated for epoch {epoch} ({record_type})"
            )
        return sum(epoch_correct) / len(epoch_correct)

    def record_forced_choice(
        self,
        epoch,
        record_type,
        src_txts,
        grammatical_srs,
        foil_srs,
        probabilities,
    ):
        # Record forced-choice probabilities from every evaluation batch.
        for src_txt, grammatical_sr, foil_sr, batch_probabilities in zip(
            src_txts,
            grammatical_srs,
            foil_srs,
            probabilities,
        ):
            for batch_index in range(hp.batch_size):
                source = src_txt[:, batch_index].cpu().numpy()
                _, ur_string = self.ur_alphabet.vec2word(source)
                grammatical_prob = batch_probabilities[batch_index, 0].item()
                foil_prob = batch_probabilities[batch_index, 1].item()

                self._append_base_fields(self.forced_choice_store, epoch, record_type)
                self.forced_choice_store["ur"].append(ur_string)
                self.forced_choice_store["grammatical_sr"].append(
                    grammatical_sr[batch_index]
                )
                self.forced_choice_store["foil_sr"].append(foil_sr[batch_index])
                self.forced_choice_store["grammatical_prob"].append(
                    grammatical_prob
                )
                self.forced_choice_store["foil_prob"].append(foil_prob)
                if grammatical_prob >= foil_prob:
                    self.forced_choice_store["choice"].append("grammatical")
                else:
                    self.forced_choice_store["choice"].append("foil")

    def read_vowel_intervals(self, textgrid_file):
        # Read vowel intervals from the phones tier.
        current_tier = None
        phones_tier = None
        current_interval = {}
        in_interval = False
        with Path(textgrid_file).open(encoding="utf-8") as file:
            for raw_line in file:
                line = raw_line.strip()
                if line.startswith("class = ") and '"IntervalTier"' in line:
                    if current_tier is not None and current_tier["name"] == "phones":
                        phones_tier = current_tier
                    current_tier = {"name": "", "intervals": []}
                    current_interval = {}
                    in_interval = False
                elif current_tier is not None and line.startswith("name = "):
                    current_tier["name"] = line.split("=", 1)[1].strip().strip('"')
                elif current_tier is not None and line.startswith("intervals ["):
                    current_interval = {}
                    in_interval = True
                elif current_tier is not None and in_interval and line.startswith("xmin = "):
                    current_interval["xmin"] = float(line.split("=", 1)[1].strip())
                elif current_tier is not None and in_interval and line.startswith("xmax = "):
                    current_interval["xmax"] = float(line.split("=", 1)[1].strip())
                elif current_tier is not None and in_interval and line.startswith("text = "):
                    current_interval["text"] = line.split("=", 1)[1].strip().strip('"')
                    if {"xmin", "xmax", "text"} <= current_interval.keys():
                        current_tier["intervals"].append(
                            (
                                current_interval["xmin"],
                                current_interval["xmax"],
                                current_interval["text"],
                            )
                        )
                        current_interval = {}
                        in_interval = False
        if current_tier is not None and current_tier["name"] == "phones":
            phones_tier = current_tier
        if phones_tier is None:
            raise RuntimeError(f"Could not find phones tier in {textgrid_file}")
        # Collect vowel intervals from the phones tier.
        vowel_intervals = []
        for start_time, end_time, textgrid_label in phones_tier["intervals"]:
            arpabet_label = re.sub(r"\d", "", textgrid_label)
            if arpabet_label in hp.arpabet_to_ipa:
                vowel_intervals.append(
                    (start_time, end_time, hp.arpabet_to_ipa[arpabet_label])
                )
        return vowel_intervals

    def time_to_mel_frame(self, start_time, end_time, max_frames):
        # Convert one time interval to mel-frame boundaries.
        start_frame = int(round(start_time * hp.sample_rate / 256)) + 1
        end_frame = int(round(end_time * hp.sample_rate / 256)) + 1
        start_frame = max(0, min(start_frame, max_frames - 1))
        end_frame = max(start_frame + 1, min(end_frame, max_frames))
        return start_frame, end_frame

    def record_audio_embedding(
        self,
        embedding_type,
        spectrogram,
        textgrid_file,
        word_string,
        item_index,
    ):
        # Record two vowel embeddings from one spectrogram.
        intervals = self.read_vowel_intervals(textgrid_file)
        expected_vowels = [char for char in word_string if char in hp.vowels]
        labels = [label for _, _, label in intervals]
        if len(intervals) != 2 or labels != expected_vowels:
            intervals = [(None, None, None), (None, None, None)]

        for vowel_index, (start_time, end_time, vowel_label) in enumerate(intervals):
            self.aud_embed_store["spectrogram_type"].append(embedding_type)
            self.aud_embed_store["item_index"].append(item_index)
            self.aud_embed_store["word_ref"].append(word_string)
            self.aud_embed_store["vowel_index"].append(vowel_index)
            self.aud_embed_store["vowel_label"].append(vowel_label)
            if vowel_label is None:
                for mel_index in range(self.dataset.n_mels):
                    self.aud_embed_store[f"mel_{mel_index}"].append(None)
                continue
            start_frame, end_frame = self.time_to_mel_frame(
                start_time, end_time, spectrogram.shape[1]
            )
            vowel_embed = spectrogram[:, start_frame:end_frame].mean(dim=1).cpu().tolist()
            for mel_index, value in enumerate(vowel_embed):
                self.aud_embed_store[f"mel_{mel_index}"].append(value)

    def record_vowel_distance(self):
        # Record distances between the two vowels in each spectrogram.
        embed_data = pd.DataFrame(self.aud_embed_store)
        invalid_items = embed_data.loc[
            embed_data["vowel_label"].isin([None, False]), "item_index"
        ].unique()
        embed_data = embed_data[~embed_data["item_index"].isin(invalid_items)].copy()
        feature_columns = [column for column in embed_data if column.startswith("mel_")]
        for item_index in sorted(embed_data["item_index"].unique()):
            for embedding_type in ("source", "target", "pred"):
                item_data = embed_data[
                    (embed_data["item_index"] == item_index)
                    & (embed_data["spectrogram_type"] == embedding_type)
                ].sort_values("vowel_index")
                if len(item_data) != 2:
                    continue
                first_vowel, second_vowel = item_data.iloc[0], item_data.iloc[1]
                first_embed = first_vowel[feature_columns].astype(float).to_numpy()
                second_embed = second_vowel[feature_columns].astype(float).to_numpy()
                cosine = np.dot(first_embed, second_embed) / (
                    np.linalg.norm(first_embed) * np.linalg.norm(second_embed)
                )
                self.aud_vowel_distance_store["spectrogram_type"].append(embedding_type)
                self.aud_vowel_distance_store["item_index"].append(item_index)
                self.aud_vowel_distance_store["word_ref"].append(first_vowel["word_ref"])
                self.aud_vowel_distance_store["first_vowel"].append(first_vowel["vowel_label"])
                self.aud_vowel_distance_store["second_vowel"].append(second_vowel["vowel_label"])
                self.aud_vowel_distance_store["vowel_pair"].append(
                    f"{first_vowel['vowel_label']}_{second_vowel['vowel_label']}"
                )
                self.aud_vowel_distance_store["euclidean"].append(
                    np.linalg.norm(first_embed - second_embed)
                )
                self.aud_vowel_distance_store["cosine"].append(cosine)

    def save(self):
        # Append accuracy and prediction stores to CSV files.
        self.output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.acc_store).to_csv(
            self.acc_file,
            mode="a",
            header=not self.acc_file.exists(),
            index=False,
        )
        pd.DataFrame(self.pred_store).to_csv(
            self.pred_file,
            mode="a",
            header=not self.pred_file.exists(),
            index=False,
        )
        if hp.is_variant:
            pd.DataFrame(self.forced_choice_store).to_csv(
                self.forced_choice_file,
                mode="a",
                header=not self.forced_choice_file.exists(),
                index=False,
            )
