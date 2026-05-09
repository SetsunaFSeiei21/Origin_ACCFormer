from torch import nn
import torch

class MHSA(nn.Module):
    
    def __init__(self, input_dim: int, num_heads: int, dropout: float, attn_mask = torch.Tensor):
        super().__init__()
        self.multihead_attention = nn.MultiheadAttention(embed_dim=input_dim, num_heads=num_heads, dropout = dropout, batch_first=True)
        self.attn_mask = attn_mask
        # self.attn_mask = None
        self.layer_norm = nn.LayerNorm(normalized_shape=input_dim)
        self._init_weights()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        o1,_ = self.multihead_attention(x, x, x, attn_mask = self.attn_mask)
        o2 = self.layer_norm(o1 + x)
        return o2
    
    def _init_weights(self):
        for _, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
