import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class TypingClassificationModel(nn.Module):
    def __init__(self, num_keys, num_classes, hidden_dim=48):
        super().__init__()
        self.embedding = nn.Embedding(num_keys, 8, padding_idx=0)
        self.dropout = nn.Dropout(0.15)
        self.gru = nn.GRU(12, hidden_dim, batch_first=True, bidirectional=True)
        self.classify = nn.Linear(4 * hidden_dim, num_classes)

    def forward(self, features, codes, lengths):
        key_vectors = self.dropout(self.embedding(codes))
        inputs = torch.cat((features, key_vectors), dim=-1)
        steps = inputs.size(1)
        packed = pack_padded_sequence(inputs, lengths, batch_first=True, enforce_sorted=False)
        packed_states, _ = self.gru(packed)
        states, _ = pad_packed_sequence(packed_states, batch_first=True, total_length=steps)

        mask = (torch.arange(steps)[None, :] < lengths[:, None]).unsqueeze(-1)
        count = lengths.unsqueeze(1)
        mean = (states * mask).sum(dim=1) / count
        variance = (states.square() * mask).sum(dim=1) / count - mean.square()
        std = variance.clamp_min(1e-6).sqrt()
        return self.classify(torch.cat((mean, std), dim=1))
