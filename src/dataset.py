"""Load audio and text stimuli for one experiment condition."""
import numpy as np
import pandas as pd
from scipy.io import wavfile
import torch
import torch.nn as nn
import torchaudio.transforms as T
from torch.utils.data import DataLoader, Dataset, default_collate

import hyper_params as hp


class Alphabet:
    def __init__(self, specials):
        # Initialize alphabet dictionaries.
        self.specials = specials
        self.idx2char = {}
        self.char2idx = {}
        self.char2count = {}

    def __len__(self):
        return len(self.idx2char)

    def build_alphabet(self, words):
        # Add special tokens to the alphabet.
        self.idx2char.update({index: char for index, char in enumerate(self.specials)})
        self.char2idx.update({char: index for index, char in enumerate(self.specials)})
        index = len(self.specials)

        # Add word symbols to the alphabet.
        for word in words:
            for char in word:
                if char not in self.char2idx:
                    self.idx2char[index] = char
                    self.char2idx[char] = index
                    self.char2count[char] = 1
                    index += 1
                else:
                    self.char2count[char] += 1

    def word2vec(self, word):
        # Convert one word to an index vector.
        word_vector = [self.char2idx[hp.sos_token]]
        word_vector.extend(
            [
                self.char2idx[char]
                if char in self.char2idx
                else self.char2idx[hp.unk_token]
                for char in word
            ]
        )
        word_vector.append(self.char2idx[hp.eos_token])
        return word_vector

    def vec2word(self, vector):
        # Convert one vector to a word list.
        word_list = []
        for index in vector:
            char = self.idx2char[int(index)]
            word_list.append(char)
            if char == hp.eos_token:
                break

        # Convert one word list to a string.
        word_string = ""
        for char in word_list:
            if char not in self.specials:
                word_string += char
        return word_list, word_string

    def embed2fea(self, embedding):
        # Convert the embedding tensor to a NumPy array.
        embedding_list = embedding.detach().cpu().numpy()

        # Build a symbol-indexed embedding dictionary.
        feature_space = {}
        for index, char in self.idx2char.items():
            if char not in self.specials:
                feature_space[char] = embedding_list[index]
        return feature_space


class Dataset(Dataset):
    def __init__(
        self,
        annotations_file,
        audio_dir,
        special_tokens,
        condition,
        wav2mel=True,
        power2db=True,
        device="cuda",
    ):
        # Store the dataset condition and audio directory.
        self.device = device
        self.audio_dir = audio_dir
        self.annotations = pd.read_csv(annotations_file)
        self.annotations = self.annotations[
            self.annotations["condition"] == condition
        ].reset_index(drop=True)
        self.ur_words = self.annotations["ur_string"]
        self.sr_words = self.annotations["sr_string"]

        # Store special tokens and padding index.
        self.specials = special_tokens
        self.pad_idx = self.specials.index(hp.pad_token)

        # Build the UR alphabet.
        self.ur_alphabet = Alphabet(self.specials)
        self.ur_alphabet.build_alphabet(self.ur_words)

        # Build the SR alphabet.
        self.sr_alphabet = Alphabet(self.specials)
        self.sr_alphabet.build_alphabet(self.sr_words)

        # Store audio attributes.
        self.sample_rate = hp.sample_rate
        self.n_samples = hp.n_samples
        self.n_mels = hp.n_mels

        # Store audio transformations.
        self.wav2mel = wav2mel
        self.power2db = power2db
        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=1024,
            hop_length=256,
            n_mels=self.n_mels,
        ).to(self.device)
        self.db_spectrogram = T.AmplitudeToDB(stype="power").to(self.device)

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        # Load source audio.
        src_word = self.ur_words[index]
        src_path = self.audio_dir / f"{src_word}.wav"
        src_audio, src_sr = self._load_wav(src_path)
        src_audio = src_audio.to(self.device)

        # Load target audio.
        trg_word = self.sr_words[index]
        trg_path = self.audio_dir / f"{trg_word}.wav"
        trg_audio, trg_sr = self._load_wav(trg_path)
        trg_audio = trg_audio.to(self.device)

        # Resample and pad source and target audio.
        src_audio = self._resampling(src_audio, src_sr)
        trg_audio = self._resampling(trg_audio, trg_sr)
        src_audio, trg_audio = self._padding(src_audio, trg_audio)

        # Transform source and target audio.
        if self.wav2mel:
            src_audio = self._wav_to_mel(src_audio)
            trg_audio = self._wav_to_mel(trg_audio)
        if self.power2db:
            src_audio = self._power_to_db(src_audio)
            trg_audio = self._power_to_db(trg_audio)

        # Build the source text tensor.
        src_vector = self.ur_alphabet.word2vec(src_word)
        src_tensor = torch.tensor(src_vector).to(self.device)

        # Build the target text tensor.
        trg_vector = self.sr_alphabet.word2vec(trg_word)
        trg_tensor = torch.tensor(trg_vector).to(self.device)

        return src_tensor, src_audio, trg_tensor, trg_audio

    def _load_wav(self, wav_path):
        # Load one mono WAV file.
        sample_rate, signal = wavfile.read(wav_path)
        signal = signal.astype(np.float32) / float(np.iinfo(np.int16).max)
        signal = signal[np.newaxis, :]
        return torch.from_numpy(signal), sample_rate

    def _resampling(self, signal, sample_rate):
        # Resample one waveform to the project sample rate.
        if sample_rate != self.sample_rate:
            resampler = T.Resample(sample_rate, self.sample_rate).to(self.device)
            signal = resampler(signal)
        return signal

    def _padding(self, signal1, signal2):
        # Pad both waveforms to the project sample length.
        length_signal1 = signal1.shape[1]
        length_signal2 = signal2.shape[1]
        assert (
            length_signal1 < self.n_samples and length_signal2 < self.n_samples
        ), f"All audio data should have less than {self.n_samples} samples!"
        signal1 = torch.nn.functional.pad(
            signal1,
            (1, self.n_samples - length_signal1 - 1),
        )
        signal2 = torch.nn.functional.pad(
            signal2,
            (1, self.n_samples - length_signal2 - 1),
        )
        return signal1, signal2

    def remove_padding(self, mel):
        # Identify non-padding mel frames.
        return torch.all(torch.ne(mel, -100), dim=0)

    def _wav_to_mel(self, signal):
        # Convert one waveform to a mel spectrogram.
        return self.mel_spectrogram(signal)

    def _power_to_db(self, signal):
        # Convert one power spectrogram to decibels.
        return self.db_spectrogram(signal)

    def _get_collate_fn(self):
        # Build the dataloader collate function.
        def collate_fn(batch):
            src_txts = [src_txt for src_txt, _, _, _ in batch]
            src_txts = nn.utils.rnn.pad_sequence(
                src_txts,
                batch_first=False,
                padding_value=self.pad_idx,
            )
            src_auds = default_collate([src_aud for _, src_aud, _, _ in batch])

            trg_txts = [trg_txt for _, _, trg_txt, _ in batch]
            trg_txts = nn.utils.rnn.pad_sequence(
                trg_txts,
                batch_first=False,
                padding_value=self.pad_idx,
            )
            trg_auds = default_collate([trg_aud for _, _, _, trg_aud in batch])
            return src_txts, src_auds, trg_txts, trg_auds

        return collate_fn

    def get_dataloader(self, dataset, batch_size, shuffle=True):
        # Create one dataloader for a dataset split.
        return DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self._get_collate_fn(),
            drop_last=True,
        )
