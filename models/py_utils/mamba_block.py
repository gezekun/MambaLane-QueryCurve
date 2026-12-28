import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    # https://github.com/state-spaces/mamba
    from mamba_ssm import Mamba as _FastMambaCore
except Exception:  # pragma: no cover
    _FastMambaCore = None


class ReferenceMambaCore(nn.Module):
    """Pure-PyTorch selective state-space module with exact mamba_ssm.Mamba (v2.x) parameter layout.

    Parameter names & shapes match ``mamba_ssm.Mamba`` 1-to-1:
      - A_log: (d_inner, d_state)
      - D: (d_inner,)
      - in_proj.weight: (2 * d_inner, d_model)
      - conv1d.weight: (d_inner, 1, d_conv), conv1d.bias: (d_inner,)
      - x_proj.weight: (dt_rank + 2 * d_state, d_inner)
      - dt_proj.weight: (d_inner, dt_rank), dt_proj.bias: (d_inner,)
      - out_proj.weight: (d_model, d_inner)

    Used automatically only when ``mamba_ssm`` CUDA extension is not installed
    (e.g., before compiling mamba-ssm on ARM64 / Jetson or CPU verification).
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: str = "auto",
        conv_bias: bool = True,
        bias: bool = False,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = int(expand)
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else int(dt_rank)

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=self.d_conv,
            groups=self.d_inner,
            padding=self.d_conv - 1,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner, dtype=torch.float32))
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states: (B, L, D)
        bsz, seqlen, _ = hidden_states.shape
        xz = self.in_proj(hidden_states)  # (B, L, 2 * d_inner)
        x, z = xz.chunk(2, dim=-1)

        x = x.transpose(1, 2)  # (B, d_inner, L)
        x = self.conv1d(x)[..., :seqlen]
        x = F.silu(x).transpose(1, 2).contiguous()  # (B, L, d_inner)

        x_dbl = self.x_proj(x)  # (B, L, dt_rank + 2 * d_state)
        dt, B_ssm, C_ssm = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt = F.softplus(self.dt_proj(dt))  # (B, L, d_inner)
        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)

        # Selective scan recurrence along L (typically L <= 300 in lane token maps, Q = 7 in decoder)
        state = torch.zeros(
            (bsz, self.d_inner, self.d_state),
            device=hidden_states.device,
            dtype=torch.float32,
        )
        x_f = x.float()
        dt_f = dt.float()
        B_f = B_ssm.float()
        C_f = C_ssm.float()
        D_f = self.D.float()
        ys = []
        for t in range(seqlen):
            dt_t = dt_f[:, t, :].unsqueeze(-1)  # (B, d_inner, 1)
            dA_t = torch.exp(dt_t * A.unsqueeze(0))  # (B, d_inner, d_state)
            dB_u = dt_t * B_f[:, t, :].unsqueeze(1) * x_f[:, t, :].unsqueeze(-1)
            state = state * dA_t + dB_u
            y_t = torch.sum(state * C_f[:, t, :].unsqueeze(1), dim=-1) + D_f * x_f[:, t, :]
            ys.append(y_t)

        y = torch.stack(ys, dim=1).to(hidden_states.dtype)
        y = y * F.silu(z)
        return self.out_proj(y)


def build_mamba_core(d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, force_ref: bool = False):
    import os
    use_ref = force_ref or (os.environ.get("SIVP_FORCE_PYTORCH_MAMBA", "0") == "1")
    if _FastMambaCore is not None and not use_ref:
        return _FastMambaCore(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
    return ReferenceMambaCore(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)


MambaCore = _FastMambaCore if _FastMambaCore is not None else ReferenceMambaCore


class MambaBlock(nn.Module):
    """LayerNorm + Mamba + Dropout + Residual."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba = build_mamba_core(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.mamba(x)
        x = self.dropout(x)
        return x + residual


class BiDirMambaBlock(nn.Module):
    """Bidirectional Mamba block with dedicated forward and backward SSM branches."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba_fwd = build_mamba_core(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_bwd = build_mamba_core(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        xn = self.norm(x)
        y_f = self.mamba_fwd(xn)
        y_b = torch.flip(self.mamba_bwd(torch.flip(xn, dims=[1])), dims=[1])
        y = 0.5 * (y_f + y_b)
        return residual + self.dropout(y)


class CrossScanMambaBlock(nn.Module):
    """VMamba-style 4-way 2D cross-scan block (row-fwd, row-bwd, col-fwd, col-bwd)."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba_rf = build_mamba_core(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_rb = build_mamba_core(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_cf = build_mamba_core(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_cb = build_mamba_core(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, spatial_hw=None) -> torch.Tensor:
        # x: (B, L, C) in row-major order where L = H * W
        if spatial_hw is None:
            raise ValueError("CrossScanMambaBlock requires spatial_hw=(H, W)")
        H, W = int(spatial_hw[0]), int(spatial_hw[1])
        B, L, C = x.shape
        if H * W != L:
            raise ValueError(f"spatial_hw {spatial_hw} does not match sequence length {L}")

        residual = x
        xn = self.norm(x)

        # 1. Row-major forward & backward
        y_rf = self.mamba_rf(xn)
        y_rb = torch.flip(self.mamba_rb(torch.flip(xn, dims=[1])), dims=[1])

        # 2. Column-major forward & backward: (B, H, W, C) -> (B, W, H, C) -> (B, W*H, C)
        x_col = xn.view(B, H, W, C).transpose(1, 2).contiguous().view(B, W * H, C)
        y_cf_col = self.mamba_cf(x_col)
        y_cb_col = torch.flip(self.mamba_cb(torch.flip(x_col, dims=[1])), dims=[1])

        # Restore column-major outputs back to row-major (B, H*W, C)
        y_cf = y_cf_col.view(B, W, H, C).transpose(1, 2).contiguous().view(B, L, C)
        y_cb = y_cb_col.view(B, W, H, C).transpose(1, 2).contiguous().view(B, L, C)

        y = 0.25 * (y_rf + y_rb + y_cf + y_cb)
        return residual + self.dropout(y)


class NonSelectiveSSMBlock(nn.Module):
    """Fixed-parameter sequence mixer used as a non-selective SSM surrogate baseline."""

    def __init__(self, d_model: int, d_conv: int = 4, expand: int = 2, dropout: float = 0.1):
        super().__init__()
        hidden = int(d_model * expand)
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, hidden)
        kernel_size = max(3, int(d_conv))
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.dwconv = nn.Conv1d(hidden, hidden, kernel_size=kernel_size, padding=kernel_size // 2, groups=hidden)
        self.act = nn.GELU()
        self.out_proj = nn.Linear(hidden, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        seq_len = x.size(1)
        x = self.norm(x)
        x = self.in_proj(x)
        x = x.transpose(1, 2).contiguous()
        x = self.dwconv(x)
        if x.size(-1) > seq_len:
            x = x[..., :seq_len]
        elif x.size(-1) < seq_len:
            x = torch.nn.functional.pad(x, (0, seq_len - x.size(-1)))
        x = x.transpose(1, 2).contiguous()
        x = self.act(x)
        x = self.out_proj(x)
        x = self.dropout(x)
        return x + residual


class IdentityMixerBlock(nn.Module):
    """A no-op residual block used for gate-off / encoder-disabled ablations."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.norm(x) * 0.0)


class AttentionEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int = 4, dim_feedforward: int = None, dropout: float = 0.1):
        super().__init__()
        dim_feedforward = dim_feedforward or (4 * d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor = None):
        y = self.norm1(x)
        y, _ = self.self_attn(y, y, y, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop1(y)
        y = self.ffn(self.norm2(x))
        x = x + self.drop2(y)
        return x


class SequenceEncoder(nn.Module):
    """Unified encoder wrapper supporting mamba (row/col/bidir/cross_scan), nonselective, attention, identity."""

    def __init__(
        self,
        variant: str,
        d_model: int,
        num_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        nhead: int = 4,
        scan_mode: str = "row_major",
    ):
        super().__init__()
        self.variant = str(variant).lower()
        self.scan_mode = str(scan_mode or "row_major").lower()
        alias_map = {
            "transformer": "attention",
            "attn": "attention",
            "nonselective": "nonselective_ssm",
            "none": "identity",
        }
        self.variant = alias_map.get(self.variant, self.variant)
        blocks = []
        for _ in range(num_layers):
            if self.variant == "mamba":
                if self.scan_mode in ("row_major", "col_major"):
                    blocks.append(MambaBlock(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand, dropout=dropout))
                elif self.scan_mode in ("bidir", "bidirectional"):
                    blocks.append(BiDirMambaBlock(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand, dropout=dropout))
                elif self.scan_mode in ("cross_scan", "cross", "vmamba"):
                    blocks.append(CrossScanMambaBlock(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand, dropout=dropout))
                else:
                    raise ValueError(f"Unknown encoder_scan_mode: {scan_mode}")
            elif self.variant == "nonselective_ssm":
                blocks.append(NonSelectiveSSMBlock(d_model=d_model, d_conv=d_conv, expand=expand, dropout=dropout))
            elif self.variant == "attention":
                blocks.append(AttentionEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout))
            elif self.variant == "identity":
                blocks.append(IdentityMixerBlock(d_model=d_model, dropout=dropout))
            else:
                raise ValueError(f"Unknown encoder_variant: {variant}")
        self.layers = nn.ModuleList(blocks)

    @staticmethod
    def _to_b_l_c(x: torch.Tensor, mask: torch.Tensor = None):
        if x.dim() != 3:
            raise ValueError(f"SequenceEncoder expects 3D tensor, got {x.dim()}D")
        if mask is None:
            if x.shape[0] > x.shape[1]:
                return x.permute(1, 0, 2).contiguous(), "lbc"
            return x, "blc"
        B, L = mask.shape[:2]
        if x.shape[0] == B and x.shape[1] == L:
            return x, "blc"
        if x.shape[1] == B and x.shape[0] == L:
            return x.permute(1, 0, 2).contiguous(), "lbc"
        if x.shape[0] > x.shape[1]:
            return x.permute(1, 0, 2).contiguous(), "lbc"
        return x, "blc"

    @staticmethod
    def _restore_layout(x_blc: torch.Tensor, layout: str):
        if layout == "lbc":
            return x_blc.permute(1, 0, 2).contiguous()
        return x_blc

    def forward(
        self,
        src: torch.Tensor,
        src_key_padding_mask: torch.Tensor = None,
        pos: torch.Tensor = None,
        spatial_hw=None,
        **kwargs,
    ) -> torch.Tensor:
        x, layout = self._to_b_l_c(src, src_key_padding_mask)
        if pos is not None:
            p, _ = self._to_b_l_c(pos, src_key_padding_mask)
            x = x + p
        mask = src_key_padding_mask
        if mask is not None:
            x = x.masked_fill(mask.unsqueeze(-1), 0.0)

        # Column-major scan reorders (B, H, W, C) -> (B, W, H, C) before unidirectional Mamba
        use_col_reorder = (self.variant == "mamba" and self.scan_mode == "col_major")
        if use_col_reorder:
            if spatial_hw is None:
                raise ValueError("encoder_scan_mode='col_major' requires spatial_hw=(H, W)")
            H, W = int(spatial_hw[0]), int(spatial_hw[1])
            B, L, C = x.shape
            x = x.view(B, H, W, C).transpose(1, 2).contiguous().view(B, W * H, C)
            if mask is not None:
                mask = mask.view(B, H, W).transpose(1, 2).contiguous().view(B, W * H)

        for layer in self.layers:
            if isinstance(layer, AttentionEncoderLayer):
                x = layer(x, key_padding_mask=mask)
            elif isinstance(layer, CrossScanMambaBlock):
                x = layer(x, spatial_hw=spatial_hw)
            else:
                x = layer(x)
            if mask is not None:
                x = x.masked_fill(mask.unsqueeze(-1), 0.0)

        if use_col_reorder:
            H, W = int(spatial_hw[0]), int(spatial_hw[1])
            B, L, C = x.shape
            x = x.view(B, W, H, C).transpose(1, 2).contiguous().view(B, H * W, C)

        return self._restore_layout(x, layout)


def build_sequence_encoder(
    variant: str,
    d_model: int,
    num_layers: int = 2,
    d_state: int = 16,
    d_conv: int = 4,
    expand: int = 2,
    dropout: float = 0.1,
    nhead: int = 4,
    scan_mode: str = "row_major",
):
    return SequenceEncoder(
        variant=variant,
        d_model=d_model,
        num_layers=num_layers,
        d_state=d_state,
        d_conv=d_conv,
        expand=expand,
        dropout=dropout,
        nhead=nhead,
        scan_mode=scan_mode,
    )


class MambaEncoder(SequenceEncoder):
    def __init__(self, d_model: int, num_layers: int = 2, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, dropout: float = 0.1, scan_mode: str = "row_major"):
        super().__init__("mamba", d_model, num_layers, d_state, d_conv, expand, dropout, scan_mode=scan_mode)
