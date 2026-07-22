"""Default settings for Audio T1 experiments."""
sos_token, eos_token, unk_token, pad_token = "<SOS>", "<EOS>", "<UNK>", "<PAD>"
special_tokens = [sos_token, eos_token, unk_token, pad_token]

sample_rate = 24000
n_samples = 24000
n_mels = 128
data_split_ratio = [0.8, 0.1, 0.1]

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

n_epochs = 100
save_epochs = 10
learning_rate = 1e-4
batch_size = 32
base_seed = 1234
device = "cuda"
run_mode = "train and evaluate"
audio_dir = "/path/to/audio"

conditions = ["simple_natural", "simple_unnatural", "complex_natural", "complex_unnatural"]
