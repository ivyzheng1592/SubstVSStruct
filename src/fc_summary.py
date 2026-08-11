"""Summarize forced-choice probabilities by UR vowel combination."""
from pathlib import Path

import pandas as pd

import hyper_params as hp


def get_vowel_combination(ur_string):
    """Extract the two-vowel combination from one UR string."""
    vowels = [char for char in ur_string if char in hp.vowels]
    return "_".join(vowels)


def summarize_fc(fc_file):
    """Calculate FC probability summaries from one item-level FC file."""
    fc_data = pd.read_csv(fc_file)

    # Add UR vowel combinations to every FC item.
    fc_data["vowel_combination"] = fc_data["ur"].apply(
        get_vowel_combination
    )

    # Average FC probabilities within each experimental group.
    group_columns = [
        "condition",
        "run_num",
        "epoch",
        "record_type",
        "vowel_combination",
    ]
    return fc_data.groupby(group_columns, as_index=False).agg(
        mean_grammatical_prob=("grammatical_prob", "mean"),
        n=("grammatical_prob", "size"),
        sd_grammatical_prob=("grammatical_prob", "std"),
    )


def write_fc_summary(summary_data, summary_file):
    """Write one FC summary file."""
    summary_data.to_csv(summary_file, index=False)


def main():
    # Set the item-level FC file to summarize.
    fc_file = Path("output/TRIAL_NUM/fc.csv")
    # Set the FC summary output file.
    summary_file = Path("output/TRIAL_NUM/fc_summary.csv")

    print(" - Reading FC file:")
    summary_data = summarize_fc(fc_file)

    print(" - Writing FC summary:")
    write_fc_summary(summary_data, summary_file)


if __name__ == "__main__":
    main()
