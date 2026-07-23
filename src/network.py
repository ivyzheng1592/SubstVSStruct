"""Audio sequence-to-sequence model inspired by Google Translatotron."""
import random
import torch
import torch.nn as nn
import hyper_params as hp


class AudioEncoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.prenet = nn.Linear(input_dim, hp.prenet_dim)
        self.rnn = nn.LSTM(
            hp.prenet_dim,
            hp.audio_hidden_dim,
            num_layers=hp.audio_n_layers,
            bidirectional=True,
            dropout=hp.audio_dropout,
        )
        self.dropout = nn.Dropout(hp.audio_dropout)

    def forward(self, input):
        # input = [batch_size, n_channels, n_freq, input_len]
        
        input = input.squeeze(1).permute(2, 0, 1)
        # input = [batch_size, n_freq, input_len] -> input = [input_len, batch_size, n_freq]
        prenet = self.dropout(torch.relu(self.prenet(input)))
        # prenet = [input_len, batch_size, prenet_dim]
        
        encoder_states, (hidden, cell) = self.rnn(prenet)
        # encoder_states = [input_len, batch_size, hidden_dim * 2]
        # hidden = [n_layers * 2, batch_size, hidden_dim]
        # cell = [n_layers * 2, batch_size, hidden_dim]

        return encoder_states, hidden, cell


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.W1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.W2 = nn.Linear(hidden_dim, hidden_dim)
        self.V = nn.Linear(hidden_dim, 1)

    def forward(self, encoder_states, hidden):
        # encoder_states = [src_len, batch_size, hidden_dim * 2]
        # hidden = [1, batch_size, hidden_dim]
        
        encoder_states = encoder_states.permute(1, 0, 2)
        # encoder_states = [batch_size, src_len, hidden_dim * 2]
        
        src_len = encoder_states.shape[1]
        hidden = hidden.permute(1, 0, 2).repeat(1, src_len, 1)
        # hidden = [batch_size, src_len, hidden_dim]

        score = self.V(torch.tanh(self.W1(encoder_states) + self.W2(hidden)))
        # score = [batch_size, src_len, 1]
        
        weight = torch.softmax(score, dim=1).permute(0, 2, 1)
        # weight = [batch_size, src_len, 1] -> [batch_size, 1, src_len]
        context_vector = torch.bmm(weight, encoder_states).permute(1, 0, 2)
        # context_vector = [batch_size, 1, hidden_dim * 2]
        # context_vector = [1, batch_size, hidden_dim * 2]
        
        weight = weight.squeeze(1)
        # weight = [batch_size, src_len]

        return context_vector, weight


class TextDecoder(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        assert input_dim == output_dim, (
            "Decoder input dimension and output dimension must be the same!"
        )
        self.input_dim = input_dim
        self.embedding_dim = hp.embedding_dim
        self.hidden_dim = hp.audio_hidden_dim
        self.output_dim = output_dim
        self.n_layers = hp.text_n_layers
        self.dropout = hp.text_dropout
        self.embedding = nn.Embedding(input_dim, hp.embedding_dim)
        self.rnn = nn.LSTM(
            hp.audio_hidden_dim * 2 + hp.embedding_dim,
            hp.audio_hidden_dim,
            num_layers=hp.text_n_layers,
        )
        self.fc_out = nn.Linear(hp.audio_hidden_dim * 3 + hp.embedding_dim, output_dim)
        self.dropout = nn.Dropout(self.dropout)

    def forward(self, input, context, hidden, cell):
        # input = [batch_size]
        # context = [1, batch_size, hidden_dim * 2]
        # hidden = [n_layers, batch_size, hidden_dim]
        # cell = [n_layers, batch_size, hidden_dim]
        
        input = input.unsqueeze(0)
        # input = [1, batch_size]
        embedding = self.dropout(self.embedding(input))
        # [1, batch_size, embedding_dim]
        
        rnn_input = torch.cat((embedding, context), dim=2)
        # rnn_input = [1, batch_size, hidden_dim * 2 + embedding_dim]
        decoder_state, (hidden, cell) = self.rnn(rnn_input, (hidden, cell))
        # decoder_state = [1, batch_size, hidden_dim]
        
        output = self.fc_out(torch.cat((embedding, decoder_state, context), dim=2))
        # output = [1, batch_size, output_dim]
        output = output.squeeze(0)
        # output = [batch_size, output_dim]

        return output, hidden, cell


class MultiheadAttention(nn.Module):
    def __init__(self, qdim, kdim, vdim):
        super().__init__()
        self.qdim = qdim
        self.kdim = kdim
        self.vdim = vdim
        self.num_heads = hp.num_heads
        self.dropout = hp.audio_dropout
        self.mha = nn.MultiheadAttention(
            embed_dim=self.qdim,
            num_heads=self.num_heads,
            kdim=self.kdim,
            vdim=self.vdim,
            dropout=self.dropout,
        )

    def forward(self, states, hidden):
        # states = [src_len, batch_size, hidden_dim * 2]
        # hidden = [n_layers, batch_size, hidden_dim]
        
        batch_size = hidden.shape[1]
        hidden = hidden.view(1, batch_size, -1)
        # hidden = [1, batch_size, hidden_dim * n_layers]
        
        context_vector, weight = self.mha(hidden, states, states)
        # context_vector = [1, batch_size, hidden_dim * n_layers]
        # weight = [batch_size, 1, src_len]
        weight = weight.squeeze(1)
        # weight = [batch_size, src_len]

        return context_vector, weight


class AudioSynthesizer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.prenet = nn.Linear(input_dim, hp.prenet_dim)
        self.rnn = nn.LSTM(
            hp.audio_hidden_dim * hp.audio_n_layers + hp.prenet_dim,
            hp.audio_hidden_dim,
            num_layers=hp.audio_n_layers,
            dropout=hp.audio_dropout,
        )
        self.fc_out = nn.Linear(
            hp.audio_hidden_dim * hp.audio_n_layers
            + hp.audio_hidden_dim
            + hp.prenet_dim,
            output_dim,
        )
        self.dropout = nn.Dropout(hp.audio_dropout)

    def forward(self, input, context, hidden, cell):
        # input = [batch_size, n_freq]
        # context = [1, batch_size, hidden_dim * n_layers]
        
        input = input.unsqueeze(0)
        # input = [1, batch_size, n_freq]
        prenet = self.dropout(torch.relu(self.prenet(input)))
        # prenet = [1, batch_size, prenet_dim]
        
        rnn_input = torch.cat((prenet, context), dim=2)
        # rnn_input = [1, batch_size, hidden_dim * n_layers + prenet_dim]
        synthesizer_state, (hidden, cell) = self.rnn(rnn_input, (hidden, cell))
        # synthesizer_state = [1, batch_size, hidden_dim]
        
        output = self.fc_out(torch.cat((prenet, synthesizer_state, context), dim=2))
        # output = [1, batch_size, output_dim]
        output = output.squeeze(0)
        # output = [batch_size, output_dim]

        return output, hidden, cell


class Postnet(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_depth = hp.cnn_depth
        self.conv = nn.ModuleList()
        self.norm = nn.ModuleList()
        for _ in range(self.cnn_depth):
            self.conv.append(nn.Conv2d(1, 1, kernel_size=(3, 3), padding="same"))
            self.norm.append(nn.BatchNorm2d(1))
        self.dropout = nn.Dropout(hp.audio_dropout)

    def forward(self, input):
        # input = [batch_size, 1, audio_output_dim, audio_target_len]
        
        output = input
        for i in range(self.cnn_depth):
            output = self.conv[i](output)
            output = self.norm[i](output)
            if i < self.cnn_depth - 1 or self.cnn_depth == 1:
                output = torch.tanh(output)
        output = self.dropout(output)

        return output


class Seq2Seq(nn.Module):
    def __init__(
        self,
        encoder_input_dim,
        decoder_input_dim,
        synthesizer_input_dim,
        text_output_dim,
        audio_output_dim,
        device,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.encoder_input_dim = encoder_input_dim
        self.decoder_input_dim = decoder_input_dim
        self.synthesizer_input_dim = synthesizer_input_dim
        self.hidden_dim = hp.audio_hidden_dim
        self.text_output_dim = text_output_dim
        self.audio_output_dim = audio_output_dim
        self.text_n_layers = hp.text_n_layers
        self.audio_n_layers = hp.audio_n_layers
        self.single_attention = BahdanauAttention(self.hidden_dim)
        self.multi_attention = MultiheadAttention(
            self.hidden_dim * self.audio_n_layers,
            self.hidden_dim * 2,
            self.hidden_dim * 2,
        )
        self.encoder = AudioEncoder(encoder_input_dim)
        self.decoder = TextDecoder(decoder_input_dim, text_output_dim)
        self.synthesizer = AudioSynthesizer(synthesizer_input_dim, audio_output_dim)
        self.postnet = Postnet()

    def forward(
        self,
        batch,
        txt_teacher_forcing=hp.text_teacher_forcing,
        aud_teacher_forcing=hp.audio_teacher_forcing,
    ):
        _, src_aud, trg_txt, trg_aud = batch
        # src_aud = [batch_size, n_channels, n_freq, audio_source_len]
        # trg_txt = [text_target_len, batch_size]
        # trg_aud = [batch_size, n_channels, n_freq, audio_target_len]
        
        encoder_states, _, _ = self.encoder(src_aud)
        # encoder_states = [audio_source_len, batch_size, hidden_dim * 2]

        # Text decoder.
        txt_trg_len = trg_txt.shape[0]
        aud_src_len = src_aud.shape[3]
        decoder_outputs = torch.zeros(
            txt_trg_len, hp.batch_size, self.text_output_dim
        ).to(self.device)
        decoder_predictions = torch.zeros(
            txt_trg_len, hp.batch_size
        ).to(self.device)
        decoder_attentions = torch.zeros(
            txt_trg_len, hp.batch_size, aud_src_len
        ).to(self.device)
        # decoder_outputs = [text_target_len, batch_size, text_output_dim]
        # decoder_predictions = [text_target_len, batch_size]
        # decoder_attentions = [text_target_len, batch_size, audio_source_len]
        
        hidden = torch.zeros(
            self.text_n_layers, hp.batch_size, self.hidden_dim
        ).to(self.device)
        cell = torch.zeros(
            self.text_n_layers, hp.batch_size, self.hidden_dim
        ).to(self.device)
        decoder_input = trg_txt[0]
        # decoder_input = [batch_size]

        for t in range(1, txt_trg_len):
            context_vector, weight = self.single_attention(encoder_states, hidden)
            # context_vector = [1, batch_size, hidden_dim * 2]
            # weight = [batch_size, audio_source_len]
            
            decoder_output, hidden, cell = self.decoder(
                decoder_input, context_vector, hidden, cell
            )
            
            best_guess = decoder_output.argmax(1)
            # best_guess = [batch_size]
            
            decoder_outputs[t] = decoder_output
            decoder_predictions[t] = best_guess
            decoder_attentions[t] = weight

            decoder_input = (
                trg_txt[t]
                if random.random() < txt_teacher_forcing
                else best_guess
            )

        # Audio synthesizer.
        aud_trg_len = trg_aud.shape[3]
        synthesizer_outputs = torch.zeros(
            aud_trg_len, hp.batch_size, self.audio_output_dim
        ).to(self.device)
        synthesizer_attentions = torch.zeros(
            aud_trg_len, hp.batch_size, aud_src_len
        ).to(self.device)
        # synthesizer_outputs = [audio_target_len, batch_size, audio_output_dim]
        # synthesizer_attentions = [audio_target_len, batch_size, audio_source_len]
        
        hidden = torch.zeros(
            self.audio_n_layers, hp.batch_size, self.hidden_dim
        ).to(self.device)
        cell = torch.zeros(
            self.audio_n_layers, hp.batch_size, self.hidden_dim
        ).to(self.device)
        synthesizer_input = torch.zeros(
            hp.batch_size, self.audio_output_dim
        ).to(self.device)
        
        for t in range(1, aud_trg_len):
            context_vector, weight = self.multi_attention(encoder_states, hidden)
            # context_vector = [1, batch_size, hidden_dim * n_layers]
            # weight = [batch_size, audio_source_len]
            
            synthesizer_output, hidden, cell = self.synthesizer(
                synthesizer_input, context_vector, hidden, cell
            )
            
            synthesizer_outputs[t], synthesizer_attentions[t] = synthesizer_output, weight
            
            synthesizer_input = (
                trg_aud[:, :, :, t].squeeze(1)
                if random.random() < aud_teacher_forcing
                else synthesizer_output
            )
        
        synthesizer_outputs = synthesizer_outputs.unsqueeze(1).permute(2, 1, 3, 0)
        # synthesizer_outputs = [batch_size, 1, audio_output_dim, audio_target_len]
        
        postnet_outputs = self.postnet(synthesizer_outputs)
        postnet_outputs = postnet_outputs + synthesizer_outputs
        # postnet_outputs = [batch_size, 1, audio_output_dim, audio_target_len]
        
        return (
            decoder_outputs,
            decoder_predictions,
            postnet_outputs,
            decoder_attentions,
            synthesizer_attentions,
        )
