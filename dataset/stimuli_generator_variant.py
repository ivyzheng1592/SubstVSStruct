"""Generate the cross-height rounding variant stimulus list."""
import csv
import itertools
from pathlib import Path

from stimuli_generator import (
    SYLLABLE_TEMPLATES,
    VOWELS,
    build_syllables,
)


CONDITIONS_VARIANT = [
    "consistent_natural",
    "consistent_unnatural",
    "inconsistent_natural",
    "inconsistent_unnatural",
]
WORD_TEMPLATES_VARIANT = ["VC-V", "VC-CV", "CVC-V", "CVC-CV"]
RULES = {
    "consistent_natural": {
        ("mid", "high"): "harmony",
        ("high", "mid"): "harmony",
    },
    "consistent_unnatural": {
        ("mid", "high"): "disharmony",
        ("high", "mid"): "disharmony",
    },
    "inconsistent_natural": {
        ("mid", "high"): "harmony",
        ("high", "mid"): "disharmony",
    },
    "inconsistent_unnatural": {
        ("mid", "high"): "disharmony",
        ("high", "mid"): "harmony",
    },
}


def match_sr_vowels_variant(vowels, condition, foil=False):
    """Match one grammatical or foil vowel pair to one variant condition."""
    trigger, target = vowels
    trigger_height = VOWELS[trigger][1]
    target_height = VOWELS[target][1]
    relation = RULES[condition][(trigger_height, target_height)]
    if foil:
        relation = "disharmony" if relation == "harmony" else "harmony"
    trigger_rounding = VOWELS[trigger][0]
    _, target_height, target_class = VOWELS[target]

    for candidate, features in VOWELS.items():
        rounding, candidate_height, candidate_class = features
        if (
            candidate_height == target_height
            and candidate_class == target_class
            and (rounding == trigger_rounding) == (relation == "harmony")
        ):
            return [trigger, candidate]
    raise RuntimeError(f"No {relation} vowel matches {target} and {trigger}")


def iter_rows():
    """Yield every cross-height row for every variant condition."""
    # Build legal syllables for each syllable template.
    syllables = {
        template: build_syllables(template)
        for template in SYLLABLE_TEMPLATES
    }

    # Generate rows for every condition and word template.
    for condition in CONDITIONS_VARIANT:
        for word_template in WORD_TEMPLATES_VARIANT:
            first_syll, second_syll = word_template.split("-")

            # Pair legal syllables with different vowel heights.
            for ur_syllables in itertools.product(
                syllables[first_syll],
                syllables[second_syll],
            ):
                ur_vowels = [syllable[1] for syllable in ur_syllables]
                trigger_height = VOWELS[ur_vowels[0]][1]
                target_height = VOWELS[ur_vowels[1]][1]
                if trigger_height == target_height:
                    continue
                grammatical_sr_vowels = match_sr_vowels_variant(
                    ur_vowels,
                    condition,
                )
                foil_sr_vowels = match_sr_vowels_variant(
                    ur_vowels,
                    condition,
                    foil=True,
                )

                # Build grammatical and foil syllables from UR consonants.
                grammatical_sr_syllables = [
                    (onset, sr_vowel, coda)
                    for (onset, _, coda), sr_vowel in zip(
                        ur_syllables,
                        grammatical_sr_vowels,
                    )
                ]
                foil_sr_syllables = [
                    (onset, sr_vowel, coda)
                    for (onset, _, coda), sr_vowel in zip(
                        ur_syllables,
                        foil_sr_vowels,
                    )
                ]

                # Build syllabified and unsyllabified word forms.
                ur_syll = ".".join("".join(syllable) for syllable in ur_syllables)
                grammatical_sr_syll = ".".join(
                    "".join(syllable) for syllable in grammatical_sr_syllables
                )
                foil_sr_syll = ".".join(
                    "".join(syllable) for syllable in foil_sr_syllables
                )
                grammatical_sr_string = grammatical_sr_syll.replace(".", "")
                foil_sr_string = foil_sr_syll.replace(".", "")
                yield {
                    "condition": condition,
                    "ur_syll": ur_syll,
                    "sr_syll": grammatical_sr_syll,
                    "ur_string": ur_syll.replace(".", ""),
                    "sr_string": grammatical_sr_string,
                    "grammatical_sr_syll": grammatical_sr_syll,
                    "grammatical_sr_string": grammatical_sr_string,
                    "foil_sr_syll": foil_sr_syll,
                    "foil_sr_string": foil_sr_string,
                }


def write_stimuli(output_dir):
    """Write the full variant stimulus list to the output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "stimuli_variant.csv"
    fields = [
        "condition",
        "ur_syll",
        "sr_syll",
        "ur_string",
        "sr_string",
        "grammatical_sr_syll",
        "grammatical_sr_string",
        "foil_sr_syll",
        "foil_sr_string",
    ]
    with output_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(iter_rows())
    return output_file


def main():
    # Set the directory where stimuli_variant.csv will be written.
    output_dir = Path("dataset")

    print(" - Generating variant stimuli:")
    output_file = write_stimuli(output_dir)
    print(f"Generated 176,256 rows in {output_file}")


if __name__ == "__main__":
    main()
