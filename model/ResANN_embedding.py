from torch import nn
import torch
from dataclasses import field
from layer import ResBlock
from typing import Dict, List, Union
from layer.ResBlock import ResBlock

class ResANN_embedding(nn.Module):
    
    def __init__(self, feature_engineering_dim: int, embedding_dim: int,
                hidden_dim: int, output_dim: int, dropout: float,
                num_res_blocks: int, device:torch.device, device_message: field):
        super().__init__()
        layer = []
        layer.append(nn.Linear(feature_engineering_dim + 2 * len(device_message.default_factory()) * embedding_dim, hidden_dim))
        layer.append(nn.ReLU())
        layer.append(nn.Dropout(dropout))
        for _ in range(num_res_blocks):
            layer.append(ResBlock(hidden_dim, dropout))
        layer.append(nn.Linear(hidden_dim, output_dim))
        self.network = nn.Sequential(*layer)
        self.embedding_dim = embedding_dim
        self.device_message = device_message.default_factory()
        device_embedding_dict = self.get_device_embedding()
        function_embedding_dict = self.get_function_embedding()
        self.device_name_lst = device_embedding_dict['device_name']
        self.function_name_lst = function_embedding_dict['function_name']
        self.device_embedding = device_embedding_dict['embedding']
        self.function_embedding = function_embedding_dict['embedding']
        self.device = device
        self._linear_layer_index = self.get_linear_layer_index()
        self.to(device)
        self._init_weights()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        additional_embedding = self.get_additional_message(x)
        x = torch.cat([x, additional_embedding], dim=1)
        return self.network(x)
    
    def get_additional_message(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        embeddings_to_cat = []  # 使用列表来收集所有 embedding 片段

        for idx, (_, value) in enumerate(self.device_message.items()):
            device_type = value["device_type"]
            device_function = value['device_function']
            
            # 注意：这里的索引张量也应该放在正确的设备上
            device_idx = torch.tensor(self.device_name_lst.index(device_type), device=self.device)
            device_type_embedding = self.device_embedding(device_idx).unsqueeze(0) # 直接使用 embedding 模块，更简洁

            device_function_embedding = torch.zeros(size=(1, self.embedding_dim), device=self.device)
            for function in device_function:
                function_idx = torch.tensor(self.function_name_lst.index(function), device=self.device)
                # 同样，直接使用 embedding 模块
                function_embedding = self.function_embedding(function_idx)
                device_function_embedding = device_function_embedding + function_embedding.unsqueeze(0)
            
            # 将当前设备的 type 和 function embedding 拼接起来
            combined_embedding = torch.cat([device_type_embedding, device_function_embedding], dim=1)
            embeddings_to_cat.append(combined_embedding)

        # 将所有设备的 embedding 片段在特征维度上拼接
        additional_tensor = torch.cat(embeddings_to_cat, dim=1)
        
        # 扩展到整个批次
        additional_tensor = additional_tensor.repeat(batch_size, 1)
        return additional_tensor
    
    def get_device_embedding(self) -> Dict[str, Union[nn.Embedding, List[str]]]:
        device_message = self.device_message.copy()
        result = {}
        device_name = []
        for _, message in device_message.items():
            if message["device_type"] not in device_name:
                device_name.append(message["device_type"])
        result['device_name'] = device_name
        result['embedding'] = nn.Embedding(len(device_name), self.embedding_dim)
        
        return result
    
    def get_function_embedding(self) -> Dict[str, Union[nn.Embedding, List[str]]]:
        device_message = self.device_message.copy()
        result = {}
        function_name = []
        for _, message in device_message.items():
            for function in message["device_function"]:
                if function not in function_name:
                    function_name.append(function)
        result['function_name'] = function_name
        result['embedding'] = nn.Embedding(len(function_name), self.embedding_dim)
        
        return result
        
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
                
    def _init_weights(self) -> None:
        # 遍历模型中所有的模块
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
