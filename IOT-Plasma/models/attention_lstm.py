import torch
import torch.nn as nn


class AttentionLSTM(nn.Module):

    def __init__(self, input_size, hidden_size, output_size):
        super(AttentionLSTM, self).__init__()

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        # Attention layer
        self.attention = nn.Linear(hidden_size, 1)

        # Fully connected output layer
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):

        # LSTM output
        lstm_out, _ = self.lstm(x)

        # Attention weights
        attention_weights = torch.softmax(
            self.attention(lstm_out),
            dim=1
        )

        # Context vector
        context_vector = torch.sum(
            attention_weights * lstm_out,
            dim=1
        )

        # Final output
        output = self.fc(context_vector)

        return output