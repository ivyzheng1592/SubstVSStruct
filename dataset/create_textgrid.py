"""Create initial TextGrids and MFA mappings for the audio stimuli."""
import csv
from pathlib import Path

import torchaudio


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


def create_textgrid(output_path, duration, label):
    """Create one whole-word TextGrid."""
    textgrid_content = f"""File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = {duration}
tiers? <exists>
size = 1
item []:
    item [1]:
        class = "IntervalTier"
        name = "Danielle"
        xmin = 0
        xmax = {duration}
        intervals: size = 1
        intervals [1]:
            xmin = 0
            xmax = {duration}
            text = "{label}"
"""
    output_path.write_text(textgrid_content, encoding="utf-8")


def get_wav_duration(wav_path):
    """Measure one WAV file's duration."""
    waveform, sample_rate = torchaudio.load(str(wav_path))
    return waveform.shape[1] / sample_rate


def ipa_to_english(syllables):
    """Convert one syllabified IPA form to an MFA word label."""
    return "".join(IPA_TO_ENGLISH[phone] for phone in syllables if phone != ".")


def ipa_to_arpabet(syllables):
    """Convert one syllabified IPA form to an MFA phone sequence."""
    phones = []
    for syllable_index, syllable in enumerate(syllables.split(".")):
        stress = "1" if syllable_index == 0 else "0"
        for phone in syllable:
            arpabet_phone = IPA_TO_ARPABET[phone]
            if phone in VOWELS:
                arpabet_phone += stress
            phones.append(arpabet_phone)
    return " ".join(phones)


def load_stimuli(stimuli_file):
    """Collect every audio stem and syllabified form from the stimulus list."""
    stimuli = {}
    with stimuli_file.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            for column in ("ur_syll", "sr_syll"):
                syllables = row[column]
                stimuli[syllables.replace(".", "")] = syllables
    return stimuli


def write_mappings(stimuli, mapping_file, dictionary_file):
    """Write the TextGrid mapping and MFA pronunciation dictionary."""
    with mapping_file.open("w", encoding="utf-8", newline="") as mapping:
        with dictionary_file.open("w", encoding="utf-8", newline="") as dictionary:
            for stem, syllables in sorted(stimuli.items()):
                label = ipa_to_english(syllables)
                mapping.write(f"{stem}\t{label}\n")
                dictionary.write(f"{label}\t{ipa_to_arpabet(syllables)}\n")


def create_textgrids_for_folder(wav_folder, mapping):
    """Create one TextGrid for every WAV file in a folder."""
    wav_files = sorted(wav_folder.glob("*.wav"))
    for wav_file in wav_files:
        duration = get_wav_duration(wav_file)
        label = mapping.get(wav_file.stem, wav_file.stem)
        textgrid_file = wav_folder / f"{wav_file.stem}.TextGrid"
        create_textgrid(textgrid_file, duration, label)
        print(f"Created: {textgrid_file.name} (duration: {duration:.2f}s)")
    print(f"Total TextGrid files created: {len(wav_files)}")


def main():
    # Set the stimulus list used to build MFA mappings.
    stimuli_file = Path("dataset/stimuli.csv")
    # Set the directory containing the WAV files.
    wav_folder = Path("/path/to/audio")
    # Set the TextGrid label mapping file.
    mapping_file = Path("dataset/textgrid_mapping.tsv")
    # Set the MFA pronunciation dictionary file.
    dictionary_file = Path("dataset/mfa_dictionary.txt")

    print(" - Reading stimulus list:")
    stimuli = load_stimuli(stimuli_file)
    print(f"Found {len(stimuli)} unique audio forms")

    print(" - Writing MFA mappings:")
    write_mappings(stimuli, mapping_file, dictionary_file)

    print(" - Creating TextGrids:")
    mapping = {stem: ipa_to_english(syllables) for stem, syllables in stimuli.items()}
    create_textgrids_for_folder(wav_folder, mapping)


if __name__ == "__main__":
    main()
