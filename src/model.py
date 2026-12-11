import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv

# ==========================================
# BASELINE MODELS FOR COMPARISON
# ==========================================


import torch
import torch.nn as nn
from torch_geometric.nn import GATConv, GCNConv


class SingleGCNPredictor(nn.Module):

    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.link_pred = nn.Sequential(
            nn.Linear(out_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
        )

    def encode(self, x, edge_index, edge_index_content=None):
        """Standard GCN encoding using structural edges."""
        h = torch.relu(self.conv1(x, edge_index))
        return self.conv2(h, edge_index)

    def decode(self, z, edge_label_index):
        """Decode link probability between node pairs."""
        src, dst = edge_label_index[0], edge_label_index[1]
        edge_feat = torch.cat([z[src], z[dst]], dim=-1)
        return self.link_pred(edge_feat).squeeze(-1)

    def forward(self, x, edge_index, edge_label_index, edge_index_content=None):
        z = self.encode(x, edge_index, edge_index_content)
        return self.decode(z, edge_label_index)


class SingleGATPredictor(nn.Module):

    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=1)
        self.conv2 = GATConv(hidden_channels, out_channels, heads=1)
        self.link_pred = nn.Sequential(
            nn.Linear(out_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
        )

    def encode(self, x, edge_index, edge_index_content=None):
        """Standard GAT encoding using structural edges."""
        h = torch.relu(self.conv1(x, edge_index))
        return self.conv2(h, edge_index)

    def decode(self, z, edge_label_index):
        """Decode link probability between node pairs."""
        src, dst = edge_label_index[0], edge_label_index[1]
        edge_feat = torch.cat([z[src], z[dst]], dim=-1)
        return self.link_pred(edge_feat).squeeze(-1)

    def forward(self, x, edge_index, edge_label_index, edge_index_content=None):
        z = self.encode(x, edge_index, edge_index_content)
        return self.decode(z, edge_label_index)

class DualChannelGNNPredictor(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        # کانال ساختاری (GCN)

        self.struct_conv1 = GCNConv(in_channels, hidden_channels)
        self.struct_conv2 = GCNConv(hidden_channels, out_channels)
        # کانال محتوایی با توجه (GAT)

        self.content_conv1 = GATConv(
            in_channels, hidden_channels, heads=2, concat=False
        )
        self.content_conv2 = GATConv(
            hidden_channels, out_channels, heads=1, concat=False
        )

        # دکودر MLP
        combined_dim = (out_channels * 2) * 2
        self.mlp = nn.Sequential(
            nn.Linear(combined_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_channels, 1),
        )

    # ✅ دریافت ۳ ورودی: ویژگی گره‌ها، یال‌های ساختاری، یال‌های محتوایی
    def encode(self, x, edge_index_struct, edge_index_content):
        # processing structural channel
        z_struct = F.relu(self.struct_conv1(x, edge_index_struct))
        z_struct = self.struct_conv2(z_struct, edge_index_struct)

        # processing content channel
        z_content = F.relu(self.content_conv1(x, edge_index_content))
        z_content = self.content_conv2(z_content, edge_index_content)

        # Concatenating channels
        return torch.cat([z_struct, z_content], dim=-1)
        

    def decode(self, z, edge_label_index):
        src, dst = edge_label_index[0], edge_label_index[1]
        edge_features = torch.cat([z[src], z[dst]], dim=-1)
        return self.mlp(edge_features).squeeze()