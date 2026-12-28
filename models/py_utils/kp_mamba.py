import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import system_configs
from .position_encoding import build_position_encoding
from .transformer import TransformerDecoder, TransformerDecoderLayer
from .backbone import build_backbone
from .mamba_block import build_sequence_encoder


class MLP(nn.Module):
    """Very simple multi-layer perceptron (FFN)."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class ChannelRecalibration(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        reduction = max(1, int(reduction))
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.fc(self.pool(x))
        return x * scale


class kp_mamba(nn.Module):
    """LSTR-style KP model with switchable encoder/scan/query-order/curve ablations."""

    def __init__(self, flag: bool = False):
        super().__init__()
        self.flag = flag

        cfg = system_configs.full

        hidden_dim = system_configs.attn_dim
        num_queries = system_configs.num_queries
        num_cls = system_configs.lane_categories
        drop_out = system_configs.drop_out
        num_heads = system_configs.num_heads
        dim_feedforward = system_configs.dim_feedforward
        dec_layers = system_configs.dec_layers
        lsp_dim = system_configs.lsp_dim
        mlp_layers = system_configs.mlp_layers
        aux_loss = system_configs.aux_loss
        pos_type = system_configs.pos_type
        pre_norm = system_configs.pre_norm
        return_intermediate = system_configs.return_intermediate

        backbone_name = cfg.get("backbone", "resnet18")
        pretrained_backbone = bool(cfg.get("pretrained_backbone", True))
        mamba_layers = int(cfg.get("mamba_layers", system_configs.enc_layers))
        mamba_d_state = int(cfg.get("mamba_d_state", 16))
        mamba_d_conv = int(cfg.get("mamba_d_conv", 4))
        mamba_expand = int(cfg.get("mamba_expand", 2))
        mamba_dropout = float(cfg.get("mamba_dropout", drop_out))

        self.encoder_variant = str(cfg.get("encoder_variant", "mamba")).lower()
        self.encoder_scan_mode = str(cfg.get("encoder_scan_mode", "row_major")).lower()
        token_mode = cfg.get("encoder_token_mode", cfg.get("tokenization", "grid"))
        token_mode = str(token_mode).lower()
        if token_mode in {"grid", "flat"}:
            self.encoder_token_mode = "flat"
        elif token_mode in {"row_strip", "strip"}:
            self.encoder_token_mode = "strip"
        else:
            self.encoder_token_mode = token_mode
        self.encoder_strip_size = max(
            1, int(cfg.get("encoder_strip_size", cfg.get("strip_size", 16 if self.encoder_token_mode == "strip" else 1)))
        )
        # Legacy shared-weight flip flag kept false when dedicated BiDirMambaBlock / CrossScanMambaBlock is used
        self.encoder_bidir = bool(cfg.get("encoder_bidir", cfg.get("strip_bidir", False))) and (
            self.encoder_scan_mode in {"row_major", "col_major"}
        )
        channel_mode = str(cfg.get("channel_recalibration", "none")).lower()
        self.use_channel_recalibration = bool(cfg.get("use_channel_recalibration", channel_mode == "se"))
        curve_mode = str(cfg.get("shared_curve_mode", cfg.get("curve_head_mode", "shared_mean"))).lower()
        curve_alias = {
            "shared_mean": "mean",
            "independent": "per_query",
            "direct": "direct",
            "none": "none",
        }
        self.shared_curve_mode = curve_alias.get(curve_mode, curve_mode)

        # Optional query permutation for Reviewer Comment 7 (order sensitivity test)
        raw_perm = cfg.get("query_perm", None)
        if raw_perm is not None:
            perm = [int(i) for i in raw_perm]
            if sorted(perm) != list(range(num_queries)):
                raise ValueError(f"query_perm must be a permutation of 0..{num_queries - 1}, got {perm}")
            inv_perm = [0] * num_queries
            for new_pos, orig_idx in enumerate(perm):
                inv_perm[orig_idx] = new_pos
            self.query_perm = perm
            self.query_inv_perm = inv_perm
        else:
            self.query_perm = None
            self.query_inv_perm = None

        self.backbone = build_backbone(name=backbone_name, pretrained=pretrained_backbone)
        if hasattr(self.backbone, "layer4"):
            self.layer4 = self.backbone.layer4

        channel_reduction = int(cfg.get("channel_reduction", 16))
        self.channel_recalibration = (
            ChannelRecalibration(self.backbone.out_channels, channel_reduction)
            if self.use_channel_recalibration
            else nn.Identity()
        )

        self.input_proj = nn.Conv2d(self.backbone.out_channels, hidden_dim, kernel_size=1)
        self.position_embedding = build_position_encoding(hidden_dim=hidden_dim, type=pos_type)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        self.encoder = build_sequence_encoder(
            variant=self.encoder_variant,
            d_model=hidden_dim,
            num_layers=mamba_layers,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
            dropout=mamba_dropout,
            nhead=num_heads,
            scan_mode=self.encoder_scan_mode,
        )

        dec_mamba = str(cfg.get("dec_mamba", "none")).lower().replace("+", "_")
        dec_mamba = dec_mamba.replace("__", "_").strip()
        if dec_mamba == "selfffn":
            dec_mamba = "self_ffn"
        use_mamba_self = dec_mamba in {"self", "self_ffn"}
        use_mamba_ffn = dec_mamba in {"ffn", "self_ffn"}

        dec_mamba_d_state = int(cfg.get("dec_mamba_d_state", mamba_d_state))
        dec_mamba_d_conv = int(cfg.get("dec_mamba_d_conv", mamba_d_conv))
        dec_mamba_expand = int(cfg.get("dec_mamba_expand", mamba_expand))
        dec_mamba_self_tokenwise = bool(cfg.get("dec_mamba_self_tokenwise", False))
        dec_mamba_ffn_tokenwise = bool(cfg.get("dec_mamba_ffn_tokenwise", True))

        decoder_layer = TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=drop_out,
            activation="relu",
            normalize_before=pre_norm,
            use_mamba_self=use_mamba_self,
            use_mamba_ffn=use_mamba_ffn,
            mamba_d_state=dec_mamba_d_state,
            mamba_d_conv=dec_mamba_d_conv,
            mamba_expand=dec_mamba_expand,
            mamba_self_tokenwise=dec_mamba_self_tokenwise,
            mamba_ffn_tokenwise=dec_mamba_ffn_tokenwise,
        )

        decoder_norm = nn.LayerNorm(hidden_dim)
        self.decoder = TransformerDecoder(
            decoder_layer, dec_layers, decoder_norm, return_intermediate=return_intermediate
        )

        self.class_embed = nn.Linear(hidden_dim, num_cls)
        self.enable_scene_exist_head = bool(cfg.get("enable_scene_exist_head", False))
        if self.enable_scene_exist_head:
            scene_hidden = max(8, hidden_dim // 2)
            self.scene_exist_head = nn.Sequential(
                nn.Linear(hidden_dim, scene_hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(float(cfg.get("scene_head_dropout", 0.1))),
                nn.Linear(scene_hidden, 1),
            )
        else:
            self.scene_exist_head = None

        specific_out_dim = lsp_dim if self.shared_curve_mode == "direct" else (lsp_dim - 4)
        self.specific_embed = MLP(hidden_dim, hidden_dim, specific_out_dim, mlp_layers)
        self.shared_embed = MLP(hidden_dim, hidden_dim, 4, mlp_layers)

        self.aux_loss = aux_loss

    def set_query_permutation(self, perm):
        """Dynamically set or clear query sequence permutation (e.g. for inference-time permutation eval)."""
        if perm is None:
            self.query_perm = None
            self.query_inv_perm = None
            return
        num_queries = self.query_embed.num_embeddings
        perm = [int(i) for i in perm]
        if sorted(perm) != list(range(num_queries)):
            raise ValueError(f"perm must be a permutation of 0..{num_queries - 1}, got {perm}")
        inv_perm = [0] * num_queries
        for new_pos, orig_idx in enumerate(perm):
            inv_perm[orig_idx] = new_pos
        self.query_perm = perm
        self.query_inv_perm = inv_perm

    def _tokenize(self, src, pos, pmasks):
        if self.encoder_token_mode == "flat" or self.encoder_strip_size <= 1:
            H, W = int(src.shape[-2]), int(src.shape[-1])
            src_t = src.flatten(2).permute(2, 0, 1)
            pos_t = pos.flatten(2).permute(2, 0, 1)
            mask_t = pmasks.flatten(1)
            return src_t, pos_t, mask_t, (H, W)

        if self.encoder_token_mode != "strip":
            raise ValueError(f"Unknown encoder_token_mode: {self.encoder_token_mode}")

        strip = self.encoder_strip_size
        B, C, H, W = src.shape
        new_h = math.ceil(H / strip)
        pad_h = new_h * strip - H
        if pad_h > 0:
            src = F.pad(src, (0, 0, 0, pad_h), mode="replicate")
            pos = F.pad(pos, (0, 0, 0, pad_h), mode="replicate")
            pmasks = F.pad(pmasks.float(), (0, 0, 0, pad_h), value=1).bool()
        H2 = src.shape[-2]
        Hs = H2 // strip
        src = src.view(B, C, Hs, strip, W).mean(dim=3)
        pos = pos.view(B, C, Hs, strip, W).mean(dim=3)
        pmasks = pmasks.view(B, Hs, strip, W).any(dim=2)
        src_t = src.flatten(2).permute(2, 0, 1)
        pos_t = pos.flatten(2).permute(2, 0, 1)
        mask_t = pmasks.flatten(1)
        return src_t, pos_t, mask_t, (Hs, W)

    def _encode(self, src, key_padding_mask, pos, spatial_hw):
        memory = self.encoder(src, src_key_padding_mask=key_padding_mask, pos=pos, spatial_hw=spatial_hw)
        if self.encoder_bidir:
            src_r = torch.flip(src, dims=[0])
            pos_r = torch.flip(pos, dims=[0]) if pos is not None else None
            mask_r = torch.flip(key_padding_mask, dims=[1]) if key_padding_mask is not None else None
            memory_r = self.encoder(src_r, src_key_padding_mask=mask_r, pos=pos_r, spatial_hw=spatial_hw)
            memory_r = torch.flip(memory_r, dims=[0])
            memory = 0.5 * (memory + memory_r)
        return memory

    def _build_curves(self, hs_last):
        specific = self.specific_embed(hs_last)
        if self.shared_curve_mode == "direct":
            return specific
        shared = self.shared_embed(hs_last)
        if self.shared_curve_mode == "mean":
            shared_term = shared.mean(dim=1, keepdim=True).repeat(1, specific.shape[1], 1)
        elif self.shared_curve_mode == "per_query":
            shared_term = shared
        elif self.shared_curve_mode == "none":
            shared_term = torch.zeros_like(shared)
        else:
            raise ValueError(f"Unknown shared_curve_mode: {self.shared_curve_mode}")
        pred_curves = torch.cat([specific[:, :, :2], shared_term, specific[:, :, 2:]], dim=-1)
        return pred_curves

    def forward(self, images, masks):
        xs = self.backbone(images)
        src = xs[-1] if isinstance(xs, (list, tuple)) else xs
        src = self.channel_recalibration(src)
        src = self.input_proj(src)

        if masks is None:
            masks = torch.zeros(
                (images.shape[0], images.shape[2], images.shape[3]),
                dtype=torch.bool,
                device=images.device,
            )
        else:
            masks = masks.squeeze(1) if masks.dim() == 4 else masks

        pmasks = F.interpolate(masks[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
        pos = self.position_embedding(src, pmasks)

        bs = src.shape[0]
        src, pos, key_padding_mask, spatial_hw = self._tokenize(src, pos, pmasks)
        memory = self._encode(src, key_padding_mask, pos, spatial_hw)

        q_weight = self.query_embed.weight
        if self.query_perm is not None:
            perm_idx = torch.as_tensor(self.query_perm, dtype=torch.long, device=q_weight.device)
            q_weight = q_weight.index_select(0, perm_idx)

        query_embed = q_weight.unsqueeze(1).repeat(1, bs, 1)
        tgt = torch.zeros_like(query_embed)
        hs = self.decoder(
            tgt,
            memory,
            memory_key_padding_mask=key_padding_mask,
            pos=pos,
            query_pos=query_embed,
        )

        # Un-permute back to canonical query slots so downstream indexing is consistent
        if self.query_inv_perm is not None:
            inv_idx = torch.as_tensor(self.query_inv_perm, dtype=torch.long, device=hs.device)
            if hs.dim() == 4:
                hs = hs.index_select(1, inv_idx)
            else:
                hs = hs.index_select(1, inv_idx)

        if hs.dim() == 4:
            hs_last = hs[-1].transpose(0, 1)
        else:
            hs_last = hs.squeeze(0).transpose(0, 1)

        outputs_class = self.class_embed(hs_last)
        pred_curves = self._build_curves(hs_last)
        out = {"pred_logits": outputs_class, "pred_curves": pred_curves}

        if self.scene_exist_head is not None:
            memory_b = memory.permute(1, 0, 2)  # [B, L, C]
            if key_padding_mask is None:
                scene_feature = memory_b.mean(dim=1)
            else:
                valid = (~key_padding_mask).unsqueeze(-1).to(memory_b.dtype)
                scene_feature = (memory_b * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
            out["pred_exist_logits"] = self.scene_exist_head(scene_feature).squeeze(-1)

        if self.aux_loss and hs.dim() == 4:
            aux = []
            for i in range(hs.shape[0] - 1):
                hsi = hs[i].transpose(0, 1)
                cls_i = self.class_embed(hsi)
                curve_i = self._build_curves(hsi)
                aux.append({"pred_logits": cls_i, "pred_curves": curve_i})
            out["aux_outputs"] = aux

        weights = None
        return out, weights
