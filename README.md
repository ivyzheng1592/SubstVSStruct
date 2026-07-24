# SubstanceVSStructure

SubstanceVSStructure investigates the learnability of phonological patterns
with neural network models. It studies rounding harmony and rounding
disharmony with a fixed, pre-generated stimulus set. The project uses only
left-to-right mappings and an audio sequence-to-sequence model.

## Experimental Conditions

The experiment compares four conditions. In every condition, the trigger is
the first vowel and the target is the second vowel.

- `simple_natural`: high targets match the trigger's rounding; other targets
  are faithful.
- `simple_unnatural`: high targets mismatch the trigger's rounding; other
  targets are faithful.
- `complex_natural`: targets match the trigger's rounding when the two vowels
  agree in height; other targets are faithful.
- `complex_unnatural`: targets mismatch the trigger's rounding when the two
  vowels agree in height; other targets are faithful.

## Dataset

The shared [stimuli.csv](dataset/stimuli.csv) contains 76,160 rows: 19,040
stimuli for each condition. It uses 17 onsets, 17 codas, and eight vowels with
rounding, height, and tense/lax specifications. The six bisyllabic templates
are `V-CV`, `V-CVC`, `CV-CV`, `VC-V`, `VC-VC`, and `CVC-V`. Tense vowels occur
in open syllables and lax vowels occur in closed syllables.

The CSV contains these columns:

```text
condition,ur_syll,sr_syll,ur_string,sr_string
```

`ur_syll` and `sr_syll` retain syllable boundaries. `ur_string` and
`sr_string` are the text labels and WAV basenames. Set `audio_dir` in
[hyper_params.py](src/hyper_params.py) to the external directory containing
the WAV files.

Generate the stimulus list with:

```bash
python3 dataset/stimuli_generator.py
```

## Model

The model is a sequence-to-sequence architecture inspired by Google
Translatotron. It encodes a source mel spectrogram, predicts the surface
string with a Bahdanau-attention text decoder, and predicts the surface mel
spectrogram with a multi-head-attention audio synthesizer and postnet.
Training therefore jointly optimizes surface-string prediction and
surface-spectrogram reconstruction.

## Training and Evaluation

For each condition and run, the experiment splits that condition's stimuli at
runtime into train, validation, and test subsets using the ratios in
`data_split_ratio`. The split is seeded with `base_seed + run_num`.

- `train and evaluate`: trains on the training split, evaluates on the test
  split, then creates attention, text-embedding, and audio-embedding
  inspection outputs from the final checkpoint.
- `tuning`: trains on the training split, evaluates on the validation split,
  then creates the same inspection outputs from the final checkpoint.
- `inspection`: loads the checkpoint from epoch `n_epochs - 1` and creates
  inspection outputs without training.

Audio-embedding inspection expects MFA-aligned TextGrids in `textgrid_dir`.
Prediction logs retain only erroneous predictions with legal syllable
structures and matching onset and coda values; they report errors in the two
vowel positions separately.

Install dependencies and run the experiment:

```bash
pip install -r requirements.txt
python3 src/main.py --device cpu
```

`main.py` accepts `--trial-num`, `--runs`, `--device`, `--n-epochs`,
`--save-epochs`, `--base-seed`, and `--run-mode`. `--trial-num` defaults to a
timestamp in `YYYYMMDDHHMM` format. Conditions and batch size are controlled
in [hyper_params.py](src/hyper_params.py).

## Outputs

Each trial writes to `output/{trial_num}/`. The accuracy and prediction CSVs,
accuracy plots, text embedding plots, and audio embedding plots are grouped
across conditions and runs. Model checkpoints and attention plots retain
run-specific subdirectories.

Typical outputs include:

- `acc.csv` and `pred.csv`
- `model_files/`
- `accuracy_plots/`
- `attention_plots/`
- `embedding_plots/`
- `audio_embedding_plots/`
