"""Experiment loop for the four language conditions."""
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import random_split

from dataset import Dataset
import hyper_params as hp
from network import Seq2Seq
from recorder import Recorder
from trainer import Trainer


def set_seed(seed):
    # Seed Python's random-number generator.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_experiment(trial_num: str, runs: range):
    """Run every configured condition for every requested random seed."""
    dataset_dir = Path("dataset")
    audio_dir = Path(hp.audio_dir)
    if hp.is_variant:
        stimuli_file = dataset_dir / "stimuli_variant.csv"
        conditions = hp.conditions_variant
    else:
        stimuli_file = dataset_dir / "stimuli.csv"
        conditions = hp.conditions_original

    for condition in conditions:
        for run_num in runs:
            seed = hp.base_seed + run_num
            set_seed(seed)

            print(" - Loading dataset:")
            dataset = Dataset(
                stimuli_file,
                audio_dir,
                hp.special_tokens,
                condition,
                device=hp.device,
            )

            print(" - Splitting dataset:")
            train_data, valid_data, test_data = random_split(dataset, hp.data_split_ratio)

            print(" - Creating dataloader:")
            train_dataloader = dataset.get_dataloader(train_data, hp.batch_size, shuffle=True)
            valid_dataloader = dataset.get_dataloader(valid_data, hp.batch_size, shuffle=False)
            test_dataloader = dataset.get_dataloader(test_data, hp.batch_size, shuffle=False)

            print(" - Initializing model:")
            encoder_input_dim = hp.n_mels
            decoder_input_dim = len(dataset.sr_alphabet)
            synthsizer_input_dim = hp.n_mels
            text_output_dim = len(dataset.sr_alphabet)
            audio_output_dim = hp.n_mels
            seq2seq = Seq2Seq(
                encoder_input_dim,
                decoder_input_dim,
                synthsizer_input_dim,
                text_output_dim,
                audio_output_dim,
                device=hp.device,
            )

            print(" - Preparing recorder:")
            recorder = Recorder(dataset, trial_num, condition, run_num)

            print(" - Training and evaluating model:")
            rep = Trainer(seq2seq, recorder)
            if hp.run_mode == "train and evaluate":
                rep.run(train_dataloader, test_dataloader, "test")
                rep.evaluate_attention(test_dataloader, eval_epoch=hp.n_epochs - 1)
                rep.evaluate_embedding()
                rep.evaluate_audio_embedding(test_dataloader, eval_epoch=hp.n_epochs - 1)
            elif hp.run_mode == "tuning":
                rep.run(train_dataloader, valid_dataloader, "valid")
                rep.evaluate_attention(valid_dataloader, eval_epoch=hp.n_epochs - 1)
                rep.evaluate_embedding()
                rep.evaluate_audio_embedding(valid_dataloader, eval_epoch=hp.n_epochs - 1)
            else:
                rep.evaluate_attention(test_dataloader, eval_epoch=hp.n_epochs - 1)
                rep.evaluate_embedding()
                rep.evaluate_audio_embedding(test_dataloader, eval_epoch=hp.n_epochs - 1)
