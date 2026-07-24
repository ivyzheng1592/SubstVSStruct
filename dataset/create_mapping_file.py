"""Create MFA mappings and a pronunciation dictionary for the stimuli."""
import csv
from pathlib import Path


IPA_TO_ENGLISH = {
    "i": "ii",
    "u": "uu",
    "e": "ee",
    "o": "oo",
    "ɪ": "i",
    "ɛ": "e",
    "ʊ": "u",
    "ɔ": "o",
    "m": "m",
    "n": "n",
    "ŋ": "ng",
    "p": "p",
    "t": "t",
    "k": "k",
    "b": "b",
    "d": "d",
    "g": "g",
    "f": "f",
    "s": "s",
    "v": "v",
    "z": "z",
    "ʃ": "sh",
    "ʒ": "zh",
    "θ": "th",
    "ð": "dh",
    "h": "h",
}
IPA_TO_ARPABET = {
    "i": "IY",
    "e": "EY",
    "u": "UW",
    "o": "OW",
    "ɪ": "IH",
    "ɛ": "EH",
    "ʊ": "UH",
    "ɔ": "AO",
    "m": "M",
    "n": "N",
    "ŋ": "NG",
    "p": "P",
    "t": "T",
    "k": "K",
    "b": "B",
    "d": "D",
    "g": "G",
    "f": "F",
    "s": "S",
    "v": "V",
    "z": "Z",
    "ʃ": "SH",
    "ʒ": "ZH",
    "θ": "TH",
    "ð": "DH",
    "h": "HH",
}
VOWELS = {"i", "e", "u", "o", "ɪ", "ɛ", "ʊ", "ɔ"}


def ipa_to_english(word):
    """Convert one IPA word to an MFA word label."""
    return "".join(IPA_TO_ENGLISH[phone] for phone in word)


def ipa_to_arpabet(word):
    """Convert one IPA word to an MFA phone sequence."""
    phones = []
    vowel_count = 0

    # Assign stress to the first and second vowel.
    for phone in word:
        arpabet_phone = IPA_TO_ARPABET[phone]
        if phone in VOWELS:
            stress = "1" if vowel_count == 0 else "0"
            arpabet_phone += stress
            vowel_count += 1
        phones.append(arpabet_phone)
    return " ".join(phones)


def load_stimuli(stimuli_file):
    """Collect every unique audio form from the stimulus list."""
    stimuli = set()
    with stimuli_file.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            stimuli.add(row["ur_string"])
            stimuli.add(row["sr_string"])
    return stimuli


def write_mappings(stimuli, mapping_file, dictionary_file):
    """Write the TextGrid mapping and MFA pronunciation dictionary."""
    with mapping_file.open("w", encoding="utf-8", newline="") as mapping:
        with dictionary_file.open("w", encoding="utf-8", newline="") as dictionary:
            for word in sorted(stimuli):
                label = ipa_to_english(word)
                mapping.write(f"{word}\t{label}\n")
                dictionary.write(f"{label}\t{ipa_to_arpabet(word)}\n")


def main():
    # Set the stimulus list used to build MFA mappings.
    stimuli_file = Path("dataset/stimuli.csv")
    # Set the TextGrid label mapping file.
    mapping_file = Path("/mnt/data/Projects/SubstanceVSStructure/dataset/textgrid.txt")
    # Set the MFA pronunciation dictionary file.
    dictionary_file = Path("/mnt/data/Projects/SubstanceVSStructure/dataset/wordlist.txt")

    print(" - Reading stimulus list:")
    stimuli = load_stimuli(stimuli_file)

    print(" - Writing mappings:")
    write_mappings(stimuli, mapping_file, dictionary_file)


if __name__ == "__main__":
    main()
