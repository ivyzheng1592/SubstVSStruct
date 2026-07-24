"""Generate WAV stimuli with Amazon Polly."""
import subprocess
from pathlib import Path

import pandas as pd
from pydub import AudioSegment


def collect_words(stimuli_file):
    """Collect unique audio filenames and syllabified pronunciations."""
    stimuli = pd.read_csv(stimuli_file)
    words = {}

    # Build each WAV basename from a syllabified pronunciation.
    for syllable_column in ("ur_syll", "sr_syll"):
        for syllables in stimuli[syllable_column].dropna().astype(str):
            words[syllables.replace(".", "")] = "'" + syllables

    print(f"Found {len(words)} unique forms in {stimuli_file.name}")
    return sorted(words.items())


def synthesize_word(syllables, output_file):
    """Synthesize one stressed IPA form with Amazon Polly."""
    ssml = f'<speak><phoneme alphabet="ipa" ph="{syllables}"></phoneme></speak>'
    command = [
        "aws",
        "polly",
        "synthesize-speech",
        "--engine",
        "neural",
        "--text-type",
        "ssml",
        "--text",
        ssml,
        "--output-format",
        "mp3",
        "--voice-id",
        "Danielle",
        str(output_file),
    ]
    subprocess.run(command, check=True)


def convert_mp3_to_wav(mp3_file, wav_file):
    """Convert one MP3 file to WAV."""
    audio = AudioSegment.from_file(mp3_file, format="mp3")
    audio.export(wav_file, format="wav")


def generate_audio(words, audio_dir):
    """Generate MP3 files with Amazon Polly."""
    audio_dir.mkdir(parents=True, exist_ok=True)

    for string, syllables in words:
        mp3_file = audio_dir / f"{string}.mp3"
        wav_file = audio_dir / f"{string}.wav"
        if mp3_file.exists() or wav_file.exists():
            print(f"Skipping existing audio: {string}")
            continue
        synthesize_word(syllables, mp3_file)
        print(f"Generated {mp3_file.name}")


def convert_audio(audio_dir):
    """Convert generated MP3 files to WAV."""
    for mp3_file in sorted(audio_dir.glob("*.mp3")):
        wav_file = audio_dir / f"{mp3_file.stem}.wav"
        if wav_file.exists():
            print(f"Skipping existing WAV: {wav_file.name}")
            continue
        convert_mp3_to_wav(mp3_file, wav_file)
        print(f"Generated {wav_file.name}")


def main():
    # Set the stimulus list used to collect audio forms.
    stimuli_csv = Path("dataset/stimuli.csv")
    # Set the external directory where MP3 and WAV files will be written.
    audio_dir = Path("/mnt/data/Projects/SubstanceVSStructure/dataset/audio")
    # Set whether MP3 files will also be converted to WAV files.
    convert_to_wav = True

    print(" - Finding words:")
    words = collect_words(stimuli_csv)

    print(" - Generating MP3 files with Amazon Polly:")
    generate_audio(words, audio_dir)

    if not convert_to_wav:
        return

    print(" - Converting MP3 files to WAV:")
    convert_audio(audio_dir)


if __name__ == "__main__":
    main()
