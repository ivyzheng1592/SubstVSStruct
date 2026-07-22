"""Static audio dataset for SubstanceVSStructure."""
from pathlib import Path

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
        # Map special tokens to their indexes.
        self.specials = specials
        self.char2idx = {char: i for i, char in enumerate(specials)}
        self.idx2char = dict(enumerate(specials))

    def build_alphabet(self, words):
        # Add sorted symbols to the alphabet.
        for char in sorted(set("".join(words))):
            if char not in self.char2idx:
                index = len(self.char2idx)
                self.char2idx[char] = index
                self.idx2char[index] = char

    def __len__(self):
        return len(self.char2idx)

    def word2vec(self, word):
        # Add SOS and EOS indexes to the word.
        return (
            [self.char2idx[hp.sos_token]]
            + [self.char2idx.get(char, self.char2idx[hp.unk_token]) for char in word]
            + [self.char2idx[hp.eos_token]]
        )

    def vec2word(self, vector):
        # Exclude special tokens from the output string.
        return "".join(
            self.idx2char[int(index)]
            for index in vector
            if self.idx2char[int(index)] not in self.specials
        )


class Dataset(Dataset):
    required_columns = {"condition", "ur_syll", "sr_syll", "ur_string", "sr_string"}

    def __init__(self, annotations_file, audio_dir, special_tokens, condition, device="cuda"):
        self.device = torch.device(device)
        self.audio_dir = Path(audio_dir)
        self.annotations = pd.read_csv(annotations_file)
        missing = self.required_columns - set(self.annotations.columns)
        if missing:
            raise ValueError(f"{annotations_file} is missing columns: {sorted(missing)}")
        self.annotations = self.annotations[
            self.annotations["condition"] == condition
        ].reset_index(drop=True)
        self.ur_words = self.annotations["ur_string"].astype(str)
        self.sr_words = self.annotations["sr_string"].astype(str)
        self.specials = special_tokens
        self.pad_idx = special_tokens.index(hp.pad_token)
        self.ur_alphabet, self.sr_alphabet = Alphabet(special_tokens), Alphabet(special_tokens)
        self.ur_alphabet.build_alphabet(self.ur_words)
        self.sr_alphabet.build_alphabet(self.sr_words)
        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=hp.sample_rate,
            n_fft=1024,
            hop_length=256,
            n_mels=hp.n_mels,
        ).to(self.device)
        self.db_spectrogram = T.AmplitudeToDB(stype="power").to(self.device)

    def __len__(self):
        return len(self.annotations)

    def _load_wav(self, stem):
        path = self.audio_dir / f"{stem}.wav"
        if not path.is_file():
            raise FileNotFoundError(f"Missing stimulus audio: {path}")
        sample_rate, signal = wavfile.read(path)
        if signal.ndim > 1:
            signal = signal[:, 0]
        signal = signal.astype(np.float32) / np.iinfo(np.int16).max
        signal = torch.from_numpy(signal).unsqueeze(0).to(self.device)
        # Resample the waveform.
        if sample_rate != hp.sample_rate:
            signal = T.Resample(sample_rate, hp.sample_rate).to(self.device)(signal)
        if signal.shape[1] >= hp.n_samples:
            raise ValueError(f"{path} is at least {hp.n_samples} samples long")
        # Pad the waveform to n_samples.
        return torch.nn.functional.pad(signal, (1, hp.n_samples - signal.shape[1] - 1))

    def __getitem__(self, index):
        src_word, trg_word = self.ur_words.iloc[index], self.sr_words.iloc[index]
        src_audio, trg_audio = self._load_wav(src_word), self._load_wav(trg_word)
        src_audio = self.db_spectrogram(self.mel_spectrogram(src_audio))
        trg_audio = self.db_spectrogram(self.mel_spectrogram(trg_audio))
        src = torch.tensor(self.ur_alphabet.word2vec(src_word), device=self.device)
        trg = torch.tensor(self.sr_alphabet.word2vec(trg_word), device=self.device)
        return src, src_audio, trg, trg_audio

    def get_dataloader(self, subset, batch_size, shuffle=True):
        def collate(batch):
            # Pad text tensors to the longest sequence.
            src_txt = nn.utils.rnn.pad_sequence([x[0] for x in batch], padding_value=self.pad_idx)
            src_aud = default_collate([x[1] for x in batch])
            trg_txt = nn.utils.rnn.pad_sequence([x[2] for x in batch], padding_value=self.pad_idx)
            trg_aud = default_collate([x[3] for x in batch])
            return src_txt, src_aud, trg_txt, trg_aud
        return DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            drop_last=True,
        )
