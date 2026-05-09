from torch import nn
import torch
from layer.ResBlock import ResBlock
from typing import List, Union

class ResANN(nn.Module):
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 dropout: float, num_res_blocks: int):
        super().__init__()
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        for _ in range(num_res_blocks):
            layers.append(ResBlock(hidden_dim, dropout))
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.network = nn.Sequential(*layers)
        self._linear_layer_index = self.get_linear_layer_index()
        self._init_weights()
        
    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return self.network(x)
        
    def _init_weights(self) -> None:
        for layer1 in self.network:
            if isinstance(layer1, nn.Linear):
                nn.init.kaiming_uniform_(layer1.weight, nonlinearity='relu')
                if layer1.bias is not None:
                    nn.init.zeros_(layer1.bias)
            elif isinstance(layer1, ResBlock):
                for _, layer2 in layer1._modules['main_branch']._modules.items():
                    if isinstance(layer2, nn.Linear):
                        nn.init.kaiming_uniform_(layer2.weight, nonlinearity='relu')
                        if layer2.bias is not None:
                            nn.init.zeros_(layer2.bias)
                    
    def get_linear_layer_index(self) -> List[Union[int, str]]:
        linear_layer_index = []
        for i, layer in enumerate(self.network):
            if isinstance(layer, nn.Linear):
                linear_layer_index.append(i)
            elif isinstance(layer, ResBlock):
                for j, sub_layer in enumerate(layer.main_branch):
                    if isinstance(sub_layer, nn.Linear):
                        linear_layer_index.append(f"{i}:{j}")
        
        return linear_layer_index
                    
    def freeze_layer(self, freeze_direction: int, freeze_layers: int) -> None:
        if freeze_direction == 0:
            linear_layers_index = self._linear_layer_index.copy()
        elif freeze_direction == 1:
            linear_layers_index = self._linear_layer_index[::-1]
        else:
            raise ValueError("freeze_direction must be 0 or 1")
        if freeze_layers > len(linear_layers_index):
            freeze_layers = len(linear_layers_index)  
        for i in range(freeze_layers):
            freeze_index = linear_layers_index[i]
            if type(freeze_index) == int:
                freeze_layer = self.network[freeze_index]
            elif type(freeze_index) == str:
                freeze_layer = self.network[int(freeze_index.split(":")[0])].main_branch[int(freeze_index.split(":")[1])]
            for param in freeze_layer.parameters():
                param.requires_grad = False

# if __name__ == '__main__':
#     model = ResANN(37,512,5,0.1,4)