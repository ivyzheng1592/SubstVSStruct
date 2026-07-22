# SubstanceVSStructure

Audio T1 experiments on rounding harmony and disharmony. The four static
conditions are `simple_natural`, `simple_unnatural`, `complex_natural`, and
`complex_unnatural`; all are left-to-right.

Place the pre-generated materials here:

```text
dataset/
  stimuli.csv
```

The shared stimuli CSV must have these columns:

```text
condition,ur_syll,sr_syll,ur_string,sr_string
```

`ur_syll` and `sr_syll` retain syllable boundaries. `ur_string` and
`sr_string` are the text labels and WAV basenames. Set `audio_dir` in
`src/hyper_params.py` to the external directory containing those WAV files.

Generate the full 76,160-row stimulus list:

```bash
python3 dataset/stimuli_generator.py
```

Generate the corresponding audio with configured AWS credentials. This uses
Amazon Polly's `Danielle` neural voice and requires FFmpeg for MP3-to-WAV
conversion:

```bash
python3 dataset/audio_generator.py
```

Set the paths in each generator's `main()` before running it.

Create whole-word TextGrids plus the MFA label mapping and pronunciation
dictionary after audio generation:

```bash
python3 dataset/create_textgrid.py
```

The generated dictionary marks the first vowel with primary stress and the
second vowel as unstressed.

Install the dependencies and run the experiment:

```bash
pip install -r requirements.txt
python3 src/main.py --device cpu
```

Use `--trial-num`, `--runs 0:5`, `--n-epochs`, `--save-epochs`, and
`--base-seed` to select the experimental run. `--trial-num` defaults to a
timestamp in `YYYYMMDDHHMM` format. Conditions and batch size are fixed in
`src/hyper_params.py`. Splits are drawn at runtime from each
condition-specific subset of the shared dataset using `base_seed + run`. Results and checkpoints are
written under `output/{trial_num}/{condition}/run{n}/`.

Run modes: `--run-mode "train and evaluate"` trains and
evaluates on the test split; `--run-mode tuning` uses the validation split;
and `--run-mode inspection` loads that trial's checkpoint from epoch
`n_epochs - 1` and evaluates it without training.
