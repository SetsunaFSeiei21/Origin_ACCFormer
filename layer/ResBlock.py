from torch import nn

class ResBlock(nn.Module):
    
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.main_branch = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout)
        )
        self.relu = nn.ReLU()
        
    def forward(self, x):
        o1 = self.main_branch(x)
        out = x + o1
        out = self.relu(out)
        return out
    
    def _init_weights(self):
        for layer in self.main_branch._modules.values():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
            
if __name__ == '__main__':
    res_block = ResBlock(32, 0.5)
    res_block._init_weights()