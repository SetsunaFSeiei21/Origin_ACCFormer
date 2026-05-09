import torch
from torch import nn

class Cross_MH(nn.Module):
    
    def __init__(self, input_dim: int, num_heads: int, dropout: float, parameter_len: int):
        super().__init__()
        self.multihead_attention = nn.MultiheadAttention(embed_dim=input_dim, num_heads=num_heads, dropout = dropout, batch_first=True)
        self.layer_norm1 = nn.LayerNorm(normalized_shape=input_dim)
        # self.layer_norm2 = nn.LayerNorm(normalized_shape=input_dim)
        layers = []
        layers.append(nn.Linear(input_dim, 4 * input_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(4 * input_dim, input_dim))
        self.network = nn.Sequential(*layers)
        self.parameter_embedding = nn.Embedding(parameter_len, input_dim)
        self._init_weights()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        o1, self.attn = self.multihead_attention(query = self.parameter_embedding.weight.unsqueeze(0).repeat(batch_size, 1, 1), key = x, value = x)
        o2 = self.layer_norm1(o1 + self.parameter_embedding.weight.unsqueeze(0).repeat(batch_size, 1, 1))
        o3 = self.network(o2)
        o4 = self.layer_norm1(o3 + o2)
        return o4
    
    def _init_weights(self):
        for _, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)
                