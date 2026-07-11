# models/fresco.py
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class HFR_Module(nn.Module):
    """Hierarchical feature reduction for dynamic edge tensors."""

    def __init__(self, dyn_dim, seq_x):
        super().__init__()
        self.feature_conv = nn.Conv3d(in_channels=dyn_dim, out_channels=1, kernel_size=1)
        self.time_conv = nn.Conv2d(in_channels=seq_x, out_channels=1, kernel_size=(1, 1))

    def forward(self, x_adj):
        # x_adj: [B, T, N, N, C]
        if x_adj is None:
            return None

        x_perm = x_adj.permute(0, 4, 1, 2, 3)
        reduced = self.feature_conv(x_perm).squeeze(1)
        reduced_adj = self.time_conv(reduced)

        min_val = reduced_adj.amin(dim=(2, 3), keepdim=True)
        max_val = reduced_adj.amax(dim=(2, 3), keepdim=True)
        denominator = torch.clamp(max_val - min_val, min=1e-4)
        # FReSCo treats compressed dynamic edges as a frozen topology prior.
        # Detaching here makes the H1 stop-gradient behavior explicit instead
        # of relying only on the downstream spectral detach in SGEF.
        return ((reduced_adj - min_val) / denominator).detach()


class SGEF_Module(nn.Module):
    """Frozen spectral graph embedding fusion."""

    def __init__(self, num_nodes, embedding_dim, spectral_dim=32):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_nodes = num_nodes
        self.spectral_dim = min(spectral_dim, num_nodes)
        if self.spectral_dim != embedding_dim:
            raise ValueError(
                "The no-spectral-projection FReSCo update requires k/spectral_dim "
                "to match embedding_dim."
            )
        self.spectral_proj = nn.Identity()
        self.output_dim = self.spectral_dim
        self.cached_static_basis = None

    def _symmetrize(self, adj):
        return torch.maximum(adj, adj.transpose(-1, -2))

    def _get_spectral_basis(self, adj_sym):
        # Keep the SADGN/FReSCo behavior that produced the stronger results:
        # cut the graph-gradient path, add self loops, and keep eigenvector 0.
        adj_sym = adj_sym.detach()
        n = adj_sym.size(-1)
        eye = torch.eye(n, dtype=adj_sym.dtype, device=adj_sym.device)
        adj_sym = adj_sym + eye

        degree = torch.sum(adj_sym, dim=-1).clamp(min=1e-4)
        degree_inv_sqrt = torch.pow(degree, -0.5)
        laplacian = eye - degree_inv_sqrt.unsqueeze(-1) * adj_sym * degree_inv_sqrt.unsqueeze(-2)
        laplacian = (laplacian + laplacian.transpose(-1, -2)) / 2.0

        jitter = torch.arange(n, dtype=laplacian.dtype, device=laplacian.device) * 1e-8
        if laplacian.dim() == 3:
            jitter = jitter.expand(laplacian.shape[0], n)
        laplacian = laplacian + torch.diag_embed(jitter)

        try:
            _, eigenvectors = torch.linalg.eigh(laplacian.double())
        except Exception:
            _, eigenvectors = torch.linalg.eigh(laplacian.cpu().double())
            eigenvectors = eigenvectors.to(adj_sym.device)

        eig_feat = eigenvectors[..., : self.spectral_dim].float()
        return eig_feat

    def forward(self, static_adj_list, dynamic_adj_batch):
        batch_size = dynamic_adj_batch.size(0) if dynamic_adj_batch is not None else 1
        embeds = []

        if self.cached_static_basis is None:
            self.cached_static_basis = []
            for adj in static_adj_list:
                eig_basis = self._get_spectral_basis(self._symmetrize(adj))
                self.cached_static_basis.append(eig_basis.detach())

        for eig_basis in self.cached_static_basis:
            eig_feat = self.spectral_proj(eig_basis)
            embeds.append(eig_feat.unsqueeze(0).expand(batch_size, -1, -1))

        if dynamic_adj_batch is not None:
            dyn_adj = self._symmetrize(dynamic_adj_batch[:, 0])
            embeds.append(self.spectral_proj(self._get_spectral_basis(dyn_adj)))

        return torch.cat(embeds, dim=-1) if embeds else None


class DualPathDecoder(nn.Module):
    """Trend-residual decoder with additive graph injection."""

    def __init__(self, seq_x, seq_y, hidden_sizes=(256, 64)):
        super().__init__()
        self.trend_linear = nn.Linear(seq_x, seq_y)
        layers = [nn.Linear(seq_x, hidden_sizes[0]), nn.ReLU()]
        for i in range(1, len(hidden_sizes)):
            layers.extend([nn.Linear(hidden_sizes[i - 1], hidden_sizes[i]), nn.ReLU()])
        layers.append(nn.Linear(hidden_sizes[-1], seq_y))
        self.res_mlp = nn.Sequential(*layers)

    def forward(self, history, graph_feature):
        return self.trend_linear(history) + self.res_mlp(history + graph_feature)


class FReSCo(nn.Module):
    """Frozen Residual Spectral Coordinates network for IPVFP forecasting."""

    def __init__(
        self,
        num_nodes,
        dyn_dim,
        seq_x,
        seq_y,
        embedding_dim=32,
        residual_channels=32,
        k=32,
        supports=None,
    ):
        super().__init__()
        self.seq_x = seq_x
        self.num_nodes = num_nodes
        self.supports = supports or []

        self.hfr = HFR_Module(dyn_dim, seq_x)
        self.sgef = SGEF_Module(num_nodes, embedding_dim, spectral_dim=k)
        self.start_conv = nn.Conv2d(2, residual_channels, (1, 1))

        num_graphs = len(self.supports) + 1
        graph_feature_dim = getattr(self.sgef, "output_dim", embedding_dim)
        self.reduce_conv = nn.Conv2d(residual_channels + num_graphs * graph_feature_dim, embedding_dim, (1, 1))
        self.decoder = DualPathDecoder(seq_x, seq_y)

    def forward(self, input_tensor, dynamic_adj):
        # input_tensor: [B, F, N, T], dynamic_adj: [B, T, N, N, C]
        batch_size, _, num_nodes, seq_len = input_tensor.shape
        history = input_tensor[:, 0, :, :]

        reduced_dyn_adj = self.hfr(dynamic_adj)
        safe_supports = [F.relu(sup) for sup in self.supports]
        sgef_out = self.sgef(safe_supports, reduced_dyn_adj)

        temporal_features = self.start_conv(input_tensor[:, :2, :, :]).permute(0, 2, 1, 3)
        sgef_expanded = sgef_out.unsqueeze(-1).expand(-1, -1, -1, seq_len)
        fused = torch.cat([temporal_features, sgef_expanded], dim=2).permute(0, 2, 1, 3)

        adj_embedding = self.reduce_conv(fused)
        adj_embedding = adj_embedding.permute(0, 2, 3, 1).reshape(batch_size * num_nodes, seq_len, -1)

        attention = torch.matmul(adj_embedding.permute(0, 2, 1), adj_embedding) / math.sqrt(seq_len)
        attention = torch.softmax(attention, dim=-1)
        adj_embedding = torch.matmul(adj_embedding, attention)

        graph_feature = torch.mean(adj_embedding, dim=2).reshape(batch_size, num_nodes, -1)
        forecast = self.decoder(history, graph_feature)
        return forecast.transpose(1, 2).unsqueeze(3)
