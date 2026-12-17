import torch
from torch import nn

class TrendModel(nn.Module):
    def __init__(self, kind, n_features, lookback, hidden=32, text_dim=0):
        super().__init__()
        self.kind = kind
        if kind == 'mlp':
            self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(lookback*n_features, hidden), nn.ReLU())
        elif kind == 'lstm':
            self.encoder = nn.LSTM(n_features, hidden, batch_first=True)
        elif kind == 'transformer':
            self.project = nn.Linear(n_features, hidden)
            self.position = nn.Parameter(torch.zeros(1, lookback, hidden))
            self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden, 4, hidden*2, dropout=.1, batch_first=True), 1)
        else:
            raise ValueError(kind)
        self.text = nn.Sequential(nn.Linear(text_dim, 16), nn.ReLU()) if text_dim else None
        self.head = nn.Sequential(nn.Dropout(.1), nn.Linear(hidden+(16 if text_dim else 0), n_features), nn.Sigmoid())

    def forward(self, x, text):
        if self.kind == 'lstm':
            h = self.encoder(x)[0][:,-1]
        elif self.kind == 'transformer':
            h = self.encoder(self.project(x)+self.position)[:,-1]
        else:
            h = self.encoder(x)
        if self.text is not None:
            h = torch.cat((h,self.text(text)), dim=1)
        return self.head(h)
