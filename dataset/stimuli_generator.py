"""Generate the rounding (dis)harmony stimulus list."""
import csv
import itertools
from pathlib import Path


ONSETS = [
    "m", "n", "p", "t", "k", "b", "d", "g", "f", "s", "v", "z", "ʃ", "ʒ", "θ", "ð", "h",
]
CODAS = [
    "m", "n", "ŋ", "p", "t", "k", "b", "d", "g", "f", "s", "v", "z", "ʃ", "ʒ", "θ", "ð",
]
VOWELS = {
    "i": ("unrounded", "high", "tense"),
    "e": ("unrounded", "mid", "tense"),
    "u": ("rounded", "high", "tense"),
    "o": ("rounded", "mid", "tense"),
    "ɪ": ("unrounded", "high", "lax"),
    "ɛ": ("unrounded", "mid", "lax"),
    "ʊ": ("rounded", "high", "lax"),
    "ɔ": ("rounded", "mid", "lax"),
}
SYLLABLE_TEMPLATES = {
    "V": "tense",
    "CV": "tense",
    "VC": "lax",
    "CVC": "lax",
}
WORD_TEMPLATES = ["V-CV", "V-CVC", "CV-CV", "VC-V", "VC-VC", "CVC-V"]
CONDITIONS = [
    "simple_natural",
    "simple_unnatural",
    "complex_natural",
    "complex_unnatural",
]


def build_syllables(template):
    """Build every legal syllable for one template."""
    vowel_class = SYLLABLE_TEMPLATES[template]
    vowels = [vowel for vowel, features in VOWELS.items() if features[2] == vowel_class]
    onsets = ONSETS if template.startswith("C") else [""]
    codas = CODAS if template.endswith("C") else [""]
    return list(itertools.product(onsets, vowels, codas))


def match_sr_vowels(vowels, condition):
    """Match one SR vowel pair to one condition."""
    trigger, target = vowels
    trigger_height = VOWELS[trigger][1]
    target_height = VOWELS[target][1]
    simple = condition.startswith("simple")
    natural = condition.endswith("_natural")
    applies = target_height == "high" if simple else trigger_height == target_height
    if not applies:
        return [trigger, target]

    relation = "harmony" if natural else "disharmony"
    _, target_height, target_class = VOWELS[target]
    trigger_rounding = VOWELS[trigger][0]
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
    """Yield every row for every condition and word template."""
    # Build legal syllables for each syllable template.
    syllables = {
        template: build_syllables(template)
        for template in SYLLABLE_TEMPLATES
    }

    # Generate rows for every condition and word template.
    for condition in CONDITIONS:
        for word_template in WORD_TEMPLATES:
            first_syll, second_syll = word_template.split("-")

            # Pair every legal first syllable with every legal second syllable.
            for ur_syllables in itertools.product(
                syllables[first_syll],
                syllables[second_syll],
            ):
                ur_vowels = [syllable[1] for syllable in ur_syllables]
                sr_vowels = match_sr_vowels(ur_vowels, condition)

                # Build SR syllables from UR consonants and SR vowels.
                sr_syllables = [
                    (onset, sr_vowel, coda)
                    for (onset, _, coda), sr_vowel in zip(ur_syllables, sr_vowels)
                ]

                # Build syllabified and unsyllabified UR and SR forms.
                ur_syll = ".".join("".join(syllable) for syllable in ur_syllables)
                sr_syll = ".".join("".join(syllable) for syllable in sr_syllables)
                yield {
                    "condition": condition,
                    "ur_syll": ur_syll,
                    "sr_syll": sr_syll,
                    "ur_string": ur_syll.replace(".", ""),
                    "sr_string": sr_syll.replace(".", ""),
                }


def write_stimuli(output_dir):
    """Write the full stimulus list to the output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "stimuli.csv"
    fields = ["condition", "ur_syll", "sr_syll", "ur_string", "sr_string"]
    with output_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(iter_rows())
    return output_file


def main():
    # Set the directory where stimuli.csv will be written.
    output_dir = Path("dataset")

    print(" - Generating stimuli:")
    output_file = write_stimuli(output_dir)
    print(f"Generated 76,160 rows in {output_file}")


if __name__ == "__main__":
    main()
