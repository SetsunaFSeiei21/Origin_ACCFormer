from torch import nn
import torch

class ANN(nn.Module):
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 dropout: float, num_hidden_layers: int):
        super().__init__()
        if num_hidden_layers < 2:
            raise ValueError("num_hidden_layers must be greater than 1")
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.network = nn.Sequential(*layers)
        self._linear_layer_index = [i for i, layer in enumerate(self.network) if isinstance(layer, nn.Linear)]
        self._init_weights()   
        
    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return self.network(x)
    
    def _init_weights(self) -> None:
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
                    
    def freeze_layer(self, freeze_direction: int, freeze_layers: int) -> None:
        if freeze_direction == 1:
            linear_layer_index = self._linear_layer_index[::-1]
        elif freeze_direction == 0:
            linear_layer_index = self._linear_layer_index.copy()
        else:
            raise ValueError("freeze_direction must be 0 or 1")
        if freeze_layers > len(linear_layer_index):
            freeze_layers = len(linear_layer_index)  
        for i in range(freeze_layers):
            freeze_index = linear_layer_index[i]
            freeze_layer = self.network[freeze_index]
            for param in freeze_layer.parameters():
                param.requires_grad = False