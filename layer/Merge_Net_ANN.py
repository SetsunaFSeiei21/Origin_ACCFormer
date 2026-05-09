import torch
from torch import nn

class Merge_Net_ANN(nn.Module):
    
    def __init__(self, feature_engineering_dim: int, embedding_dim: int, hidden_dim: int, output_dim: int, num_hidden_layers: int,
                dropout: float) -> None:
        super().__init__()
        layers = []
        layers.append(nn.Linear(feature_engineering_dim + 2 * embedding_dim, hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.network = nn.Sequential(*layers)
        self._init_weights()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
    
    def _init_weights(self) -> None:
        for module in self.network.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)