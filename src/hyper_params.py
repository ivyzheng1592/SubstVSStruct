"""Default settings for SubstanceVSStructure experiments."""

# Define text sequence boundary and fallback tokens.
sos_token, eos_token, unk_token, pad_token = "<SOS>", "<EOS>", "<UNK>", "<PAD>"
special_tokens = [sos_token, eos_token, unk_token, pad_token]

# Define audio preprocessing and dataset-split settings.
sample_rate = 24000
n_samples = 24000
n_mels = 128
data_split_ratio = [0.8, 0.1, 0.1]

# Define Audio T1 network dimensions and regularization settings.
embedding_dim = 11
prenet_dim = 64
audio_hidden_dim = 32
text_n_layers = 1
audio_n_layers = 2
num_heads = 2
cnn_depth = 1
text_dropout = 0.2
audio_dropout = 0.2
text_teacher_forcing = 0.5
audio_teacher_forcing = 0.5

# Define training, runtime, and inspection settings.
n_epochs = 100
save_epochs = 10
learning_rate = 1e-4
batch_size = 32
base_seed = 1234
device = "cuda"
run_mode = "train and evaluate" # "train and evaluate", "tuning", "inspection"
audio_dir = "/mnt/data/Projects/SubstanceVSStructure/dataset/audio"
textgrid_dir = "/mnt/data/Projects/SubstanceVSStructure/dataset/audio_segmented"

# Define original experiment conditions.
conditions_original = [
    "simple_natural",
    "simple_unnatural",
    "complex_natural",
    "complex_unnatural",
]

# Define variant experiment conditions.
conditions_variant = [
    "consistent_natural",
    "consistent_unnatural",
    "inconsistent_natural",
    "inconsistent_unnatural",
]

# Select the active experiment variant.
is_variant = False

# Define syllable inventories and licensed word structures.
onsets = [
    "m", "n", "p", "t", "k", "b", "d", "g", "f", "s", "v", "z", "ʃ", "ʒ", "θ", "ð", "h",
]
codas = [
    "m", "n", "ŋ", "p", "t", "k", "b", "d", "g", "f", "s", "v", "z", "ʃ", "ʒ", "θ", "ð",
]
word_struct = ["010-110", "010-111", "110-110", "011-010", "011-011", "111-010"]
word_struct_variant = ["011-010", "011-110", "111-010", "111-110"]

# Define vowel labels, syllable classes, and ARPABET mappings.
vowels = ["i", "e", "u", "o", "ɪ", "ɛ", "ʊ", "ɔ"]
vowel_classes = {
    "i": "tense",
    "e": "tense",
    "u": "tense",
    "o": "tense",
    "ɪ": "lax",
    "ɛ": "lax",
    "ʊ": "lax",
    "ɔ": "lax",
}
arpabet_to_ipa = {
    "IY": "i",
    "EY": "e",
    "UW": "u",
    "OW": "o",
    "IH": "ɪ",
    "EH": "ɛ",
    "UH": "ʊ",
    "AO": "ɔ",
}
