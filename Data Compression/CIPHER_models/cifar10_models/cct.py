import torch
import torch.nn as nn
import torch.nn.functional as F
import os

__all__ = ['CCT', 'cct_7_3x1']

class ConvTokenizer(nn.Module):
    """ Convolutional Tokenizer for 32x32 CIFAR-10 inputs """
    def __init__(self, in_channels=3, embedding_dim=128, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, embedding_dim, kernel_size=kernel_size,
                              stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(embedding_dim)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2) # 32x32 -> 16x16

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.maxpool(x)
        # Flatten spatial dimensions into token sequence: (N, C, H, W) -> (N, H*W, C)
        x = x.flatten(2).transpose(1, 2)
        return x

class SequencePooling(nn.Module):
    """ Attention-based Sequence Pooling across tokens """
    def __init__(self, embedding_dim):
        super().__init__()
        self.attention_pool = nn.Linear(embedding_dim, 1)

    def forward(self, x):
        # x shape: (N, L, C)
        attn_weights = F.softmax(self.attention_pool(x), dim=1) # (N, L, 1)
        pooled = torch.matmul(attn_weights.transpose(1, 2), x).squeeze(1) # (N, C)
        return pooled

class CCTBlock(nn.Module):
    """ Transformer Encoder Block for CCT """
    def __init__(self, dim=128, num_heads=4, mlp_ratio=2.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        norm_x = self.norm1(x)
        attn_out, _ = self.attn(norm_x, norm_x, norm_x)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x

class CCT(nn.Module):
    """ Compact Convolutional Transformer for native 32x32 CIFAR-10 """
    def __init__(self, img_size=32, num_classes=10, embedding_dim=128,
                 num_layers=4, num_heads=4, mlp_ratio=2.0):
        super().__init__()
        self.tokenizer = ConvTokenizer(in_channels=3, embedding_dim=embedding_dim)
        
        self.blocks = nn.ModuleList([
            CCTBlock(dim=embedding_dim, num_heads=num_heads, mlp_ratio=mlp_ratio)
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(embedding_dim)
        self.pool = SequencePooling(embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        x = self.tokenizer(x) # (N, 16*16, 128)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        x = self.pool(x)
        out = self.classifier(x)
        return out

def cct_7_3x1(pretrained=False, device='cpu', **kwargs):
    model = CCT(embedding_dim=128, num_layers=4, num_heads=4, **kwargs)
    if pretrained:
        script_dir = os.path.dirname(__file__)
        ckpt_path = os.path.join(script_dir, 'state_dicts', 'cct_7_3x1.pt')
        if os.path.exists(ckpt_path):
            state_dict = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(state_dict)
    return model
