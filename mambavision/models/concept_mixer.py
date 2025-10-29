# file: mambavision/models/concept_mixer.py
# 伪代码（非可运行）- 按照原始规划实现

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from timm.models.layers import DropPath
from einops import rearrange, repeat


class SoftRouter(nn.Module):
    """
    n->k 软分桶：X∈ℝ^{B×n×d} → (Bk∈ℝ^{B×k×d}, R∈ℝ^{B×n×k})
    """
    def __init__(self, d, k, tau=0.7, use_proj=True, sim='dot',
                 norm_in=True, norm_centers=True, route_top_p=None):
        super().__init__()
        self.d = d
        self.k = k
        self.tau = tau
        self.sim = sim
        self.norm_in = norm_in
        self.norm_centers = norm_centers
        self.route_top_p = route_top_p
        
        # 概念原型 C
        self.C = nn.Parameter(torch.randn(d, k))
        nn.init.xavier_uniform_(self.C)
        
        # 投影层
        self.W = nn.Linear(d, d) if use_proj else nn.Identity()
        
    def forward(self, X):  # X:(B,n,d)
        B, n, d = X.shape
        
        # 投影
        Xp = self.W(X)
        if self.norm_in:
            Xp = F.normalize(Xp, dim=-1)
            
        # 获取概念中心
        C = self.C
        if self.norm_centers:
            C = F.normalize(C, dim=0)
            
        # 计算相似度和路由权重
        S = torch.matmul(Xp, C)  # (B,n,k)
        tau_clamped = torch.clamp(torch.tensor(self.tau), 0.05, 2.0)
        R = F.softmax(S / tau_clamped, dim=-1)  # (B,n,k)
        
        # 可选稀疏化
        if self.route_top_p is not None:
            R = self._top_p_mask(R, p=self.route_top_p)
            
        # 聚合到桶
        Bk = torch.bmm(R.transpose(1, 2), X)  # (B,k,d)
        
        # 统计信息
        stats = {
            "route_entropy": self._entropy_per_row(R).mean(),
            "bucket_load": R.mean(dim=1)  # (B,k)
        }
        
        return Bk, R, stats
    
    def _entropy_per_row(self, R):
        """计算每行的熵"""
        log_R = torch.log(R + 1e-9)
        entropy = -(R * log_R).sum(dim=-1)  # (B,n)
        return entropy
    
    def _top_p_mask(self, R, p):
        """稀疏化路由权重"""
        sorted_R, indices = torch.sort(R, dim=-1, descending=True)
        cumsum_R = torch.cumsum(sorted_R, dim=-1)
        mask = cumsum_R <= p
        mask[..., 0] = True  # 至少保留一个
        
        # 将mask映射回原始顺序
        R_masked = torch.zeros_like(R)
        R_masked.scatter_(-1, indices, sorted_R * mask.float())
        
        # 重新归一化
        R_masked = R_masked / (R_masked.sum(dim=-1, keepdim=True) + 1e-9)
        return R_masked


class ConceptGraph(nn.Module):
    """
    k->k 概念传播：参数化 M，并做稳定化（行softmax/谱截断/对角自环）
    """
    def __init__(self, k, d, kind='diag+lowrank', rank=4,
                 add_identity=True, gate='row_softmax', spectral_clip=0.0):
        super().__init__()
        self.k = k
        self.d = d
        self.kind = kind
        self.rank = rank
        self.add_identity = add_identity
        self.gate = gate
        self.spectral_clip = spectral_clip
        
        # 根据不同的种类初始化参数
        if kind == 'full':
            self.M = nn.Parameter(torch.randn(k, k))
        elif kind == 'lowrank':
            self.U = nn.Parameter(torch.randn(k, rank))
            self.V = nn.Parameter(torch.randn(k, rank))
        elif kind == 'diag+lowrank':
            self.diag = nn.Parameter(torch.randn(k))
            self.U = nn.Parameter(torch.randn(k, rank))
            self.V = nn.Parameter(torch.randn(k, rank))
        else:
            raise ValueError(f"Unknown kind: {kind}")
            
        self.act = nn.GELU()
        self.out_norm = nn.LayerNorm(d)
        
    def _materialize_M(self):  # → (k,k)
        """组装 M，并做 gate/clip"""
        if self.kind == 'full':
            M = self.M
        elif self.kind == 'lowrank':
            M = torch.mm(self.U, self.V.t())
        elif self.kind == 'diag+lowrank':
            M = torch.diag(self.diag) + torch.mm(self.U, self.V.t())
            
        # 添加恒等项
        if self.add_identity:
            M = M + torch.eye(self.k, device=M.device)
            
        # 门控
        if self.gate == 'row_softmax':
            M = F.softmax(M, dim=-1)
        elif self.gate == 'tanh':
            M = torch.tanh(M)
            
        # 谱截断
        if self.spectral_clip > 0:
            U, S, V = torch.svd(M)
            S = torch.clamp(S, max=self.spectral_clip)
            M = torch.mm(torch.mm(U, torch.diag(S)), V.t())
            
        return M
        
    def forward(self, Bk):  # Bk:(B,k,d)
        M = self._materialize_M()  # (k,k)
        
        # 批间共享 M 进行传播
        Bk2 = torch.einsum('kj,bjd->bkd', M, Bk)
        
        # 激活和归一化
        output = self.out_norm(self.act(Bk2))
        
        stats = {"M_norm": torch.norm(M).item()}
        
        return output, stats


# ——（FT 借鉴 START）———————————————————————————————————————————————
class GlobalLatentZ(nn.Module):
    """
    【借鉴自 Free-Transformer】引入"全局潜变量" Z：
    训练/缓存期启用；推理期用 E[Z] 或单次采样 → 近零额外开销。
    """
    def __init__(self, d_in, d_z=64):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.enc = nn.Sequential(
            nn.Linear(d_in, 2 * d_z),
            nn.ReLU(),
            nn.Linear(2 * d_z, d_z)
        )
        
    def forward(self, X):  # X:(B,n,d) → z:(B,d_z)
        # 全局平均池化
        pooled = self.pool(X.transpose(1, 2)).squeeze(-1)  # (B,d)
        z = self.enc(pooled)  # (B,d_z)
        return z


class ZModulation(nn.Module):
    """
    【借鉴自 Free-Transformer】用 Z 轻量调制路由温度/图谱低秩项。
    """
    def __init__(self, d_z, rank=4):
        super().__init__()
        self.g_tau = nn.Sequential(
            nn.Linear(d_z, 1),
            nn.Sigmoid()
        )
        self.h = nn.Sequential(
            nn.Linear(d_z, rank),
            nn.Tanh()
        )
        
    def apply(self, z, router: SoftRouter, graph: ConceptGraph):
        # 调制温度
        tau_scale = 0.5 + 0.5 * self.g_tau(z).mean(dim=0)  # B 维聚合
        router.tau = torch.clamp(router.tau * tau_scale.item(), 0.05, 2.0)
        
        # 调制低秩项
        if hasattr(graph, 'U') and hasattr(graph, 'V'):
            coeff = self.h(z).mean(dim=0)  # (r,)
            # 低秩项门控
            graph.U.data = graph.U.data * (1 + coeff.unsqueeze(0))
# ——（FT 借鉴 END）———————————————————————————————————————————————


class ConceptMixerBlock(nn.Module):
    """
    n→k（SoftRouter）→ k→k（ConceptGraph）→ k→n 回写 + 残差
    """
    def __init__(self, d, k=128, tau=0.7, graph_kind='diag+lowrank',
                 graph_rank=4, residual_alpha=0.5, route_top_p=None,
                 use_z=False, d_z=64):
        super().__init__()
        self.d = d
        self.k = k
        self.residual_alpha = residual_alpha
        self.use_z = use_z
        
        # 归一化层
        self.pre_norm = nn.LayerNorm(d)
        
        # 路由器
        self.router = SoftRouter(d, k, tau, route_top_p=route_top_p)
        
        # 概念图
        self.graph = ConceptGraph(k, d, kind=graph_kind, rank=graph_rank)
        
        # MLP
        self.post_mlp = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, int(d * 2.0)),
            nn.GELU(),
            nn.Linear(int(d * 2.0), d)
        )
        
        # ——（FT 借鉴）可选的 Z 调控——
        if use_z:
            self.z_enc = GlobalLatentZ(d_in=d, d_z=d_z)
            self.z_mod = ZModulation(d_z=d_z, rank=graph_rank)
            
    def forward(self, X):  # X:(B,n,d)
        X0 = X
        X = self.pre_norm(X)
        
        # FT 借鉴：全局潜变量调制
        if self.use_z:
            z = self.z_enc(X)
            self.z_mod.apply(z, self.router, self.graph)
            
        # 路由：n -> k
        Bk, R, s1 = self.router(X)  # (B,k,d), (B,n,k)
        
        # 概念图传播：k -> k
        Bk2, s2 = self.graph(Bk)  # (B,k,d)
        
        # 回写：k -> n
        Y = torch.bmm(R, Bk2)  # (B,n,d)
        
        # 残差连接
        out = X0 + self.residual_alpha * Y
        
        # 后处理 MLP
        out = out + self.post_mlp(out)
        
        # 统计信息合并
        stats = {**s1, **s2, "k": Bk.shape[1]}
        
        return out, stats
