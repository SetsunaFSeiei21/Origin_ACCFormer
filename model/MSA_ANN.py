from layer.Cross_MH import Cross_MH
from layer.Merge_Net import Merge_Net
from layer.MHSA import MHSA
from layer.Output import Output_Net
from torch import nn
import torch
from typing import List, Union, Dict
from dataclasses import Field
from layer.ResBlock import ResBlock

MASK_VALUE = -1e9

class MSA_ANN(nn.Module):
    
    def __init__(self, feature_engineering_dim: int, embedding_dim: int, merge_hidden_dim: int, merge_output_dim: int, merge_num_res_blocks: int,
                mhsa_num_heads: int, mhsa_circuit_connection: List[List[int]], num_mhsa_blocks: int,
                ann_hidden_dim: int, ann_output_dim: int, ann_num_hidden_layers: int, dropout: float,
                device: torch.device, device_message: Field):
        super().__init__()
        super().__init__()
        layers = []
        self.merge_net = Merge_Net(feature_engineering_dim, embedding_dim, merge_hidden_dim, merge_output_dim, merge_num_res_blocks, dropout)
        layers.append(self.merge_net)
        self.attn_mask = self.get_attn_mask(mhsa_circuit_connection).to(device)
        mhsa_block = []
        for _ in range(num_mhsa_blocks):
            mhsa_block.append(MHSA(merge_output_dim, mhsa_num_heads, dropout, self.attn_mask))
        self.mhsa_blocks = nn.Sequential(*mhsa_block)
        layers.append(self.mhsa_blocks)
        self.output_net = Output_Net(merge_output_dim * len(device_message.default_factory()), ann_hidden_dim, ann_output_dim, dropout, ann_num_hidden_layers)
        # layers.append(self.output_net)
        self.network = nn.Sequential(*layers)
        self.device = device
        self.feature_engineering_dim = feature_engineering_dim
        self.device_message = device_message.default_factory()
        self.embedding_dim = embedding_dim
        self.active_device_num = self.get_active_device_num()
        device_embedding_dict = self.get_device_embedding()
        function_embedding_dict = self.get_function_embedding()
        self.device_name_lst = device_embedding_dict['device_name']
        self.function_name_lst = function_embedding_dict['function_name']
        self.device_embedding = device_embedding_dict['embedding']
        self.function_embedding = function_embedding_dict['embedding']
        self.to(device)
        self._init_weights()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        additional_message = self.get_additional_message(x)
        additional_message = additional_message.reshape(batch_size, len(self.device_message), -1)
        active_tensor = x[:, :self.active_device_num * self.feature_engineering_dim]
        passive_tensor = x[:, self.active_device_num * self.feature_engineering_dim:]
        active_tensor = active_tensor.reshape(batch_size, self.active_device_num, -1)
        passive_tensor = passive_tensor.reshape(batch_size, (len(self.device_message) - self.active_device_num), -1)
        passive_tensor = passive_tensor.repeat(1, 1, self.feature_engineering_dim)
        x = torch.cat([active_tensor, passive_tensor], dim=1)
        x = torch.cat([x, additional_message], dim=-1)
        x = self.network(x)
        x = x.reshape(batch_size, -1)
        x = self.output_net(x)
        return x
        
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
        
    def get_attn_mask(self, mhsa_circuit_connection: List[List[int]]) -> torch.Tensor:
        mask_tensor = torch.tensor(mhsa_circuit_connection)
        for i in range(mask_tensor.shape[0]):
            for j in range(mask_tensor.shape[1]):
                if mask_tensor[i][j] == 1:
                    mask_tensor[i][j] = 0
                elif mask_tensor[i][j] == 0:
                    mask_tensor[i][j] = MASK_VALUE
        
        return mask_tensor.type(torch.float32)
    
    def get_active_device_num(self):
        active_device_num = 0
        for sub_dict in self.device_message.values():
            if sub_dict['device_type'] == 'nmos' or sub_dict['device_type'] == 'pmos':
                active_device_num += 1
        
        return active_device_num
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, Merge_Net) or isinstance(module, MHSA) or isinstance(module, Cross_MH) or isinstance(module, Output_Net):
                module._init_weights()
            elif isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)
                
    def freeze_layer(self, freeze_direction: int, freeze_layers: int):
        linear_layer_index = []
        for idx, module in enumerate(self.output_net.modules()):
            if isinstance(module, nn.Linear) or isinstance(module, ResBlock):
                linear_layer_index.append(idx)
        print(linear_layer_index)
        if freeze_direction == 0:
            linear_layer_index = linear_layer_index.copy()
        elif freeze_direction == 1:
            linear_layer_index = linear_layer_index[::-1]
        all_layers = list(self.output_net.modules())
        for i in range(freeze_layers):
            layer_idx = linear_layer_index[i]
            print(layer_idx)
            freezing_layer = all_layers[layer_idx]
            for param in freezing_layer.parameters():
                param.requires_grad = False
