import torch
import torch.nn.functional as F
from torch import nn

from config import system_configs
from .misc import accuracy, get_world_size, is_dist_avail_and_initialized


class SetCriterion(nn.Module):
    """DETR-style set criterion with empty-target and scene-existence support."""

    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        cfg = system_configs.full
        self.visibility_aware_curve_loss = bool(cfg.get("visibility_aware_curve_loss", False))
        self.scene_negative_weight = float(cfg.get("scene_negative_weight", 1.0))
        print(
            "[loss config] visibility_aware_curve_loss={} scene_negative_weight={}".format(
                self.visibility_aware_curve_loss, self.scene_negative_weight
            )
        )
        self.register_buffer("empty_weight", torch.ones(self.num_classes))

    @staticmethod
    def _num_matches(indices):
        return sum(int(src.numel()) for src, _ in indices)

    def loss_labels(self, outputs, targets, indices, num_curves, log=True):
        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"]
        target_classes = torch.zeros(
            src_logits.shape[:2], dtype=torch.int64, device=src_logits.device
        )
        matched = self._num_matches(indices)
        if matched > 0:
            idx = self._get_src_permutation_idx(indices, src_logits.device)
            target_classes_o = torch.cat(
                [tgt[:, 0][j].long() for tgt, (_, j) in zip(targets, indices) if j.numel() > 0],
                dim=0,
            )
            target_classes[idx] = target_classes_o
        else:
            idx = (
                torch.empty(0, dtype=torch.int64, device=src_logits.device),
                torch.empty(0, dtype=torch.int64, device=src_logits.device),
            )
            target_classes_o = torch.empty(0, dtype=torch.int64, device=src_logits.device)

        loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)
        losses = {"loss_ce": loss_ce}
        if log:
            if matched > 0:
                losses["class_error"] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
            else:
                losses["class_error"] = src_logits.sum() * 0.0
        return losses

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_curves):
        pred_logits = outputs["pred_logits"]
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([tgt.shape[0] for tgt in targets], device=device)
        # Class 1 is lane, class 0 is background in this project.
        card_pred = (pred_logits.argmax(-1) == 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        return {"cardinality_error": card_err}

    def loss_curves(self, outputs, targets, indices, num_curves):
        assert "pred_curves" in outputs
        if self._num_matches(indices) == 0:
            zero = outputs["pred_curves"].sum() * 0.0
            return {
                "loss_lowers": zero,
                "loss_uppers": zero,
                "loss_curves": zero,
            }

        idx = self._get_src_permutation_idx(indices, outputs["pred_curves"].device)
        src_lowers = outputs["pred_curves"][:, :, 0][idx]
        src_uppers = outputs["pred_curves"][:, :, 1][idx]
        src_polys = outputs["pred_curves"][:, :, 2:][idx]

        target_lowers = torch.cat(
            [tgt[:, 1][i] for tgt, (_, i) in zip(targets, indices) if i.numel() > 0], dim=0
        )
        target_uppers = torch.cat(
            [tgt[:, 2][i] for tgt, (_, i) in zip(targets, indices) if i.numel() > 0], dim=0
        )
        target_points = torch.cat(
            [tgt[:, 3:][i] for tgt, (_, i) in zip(targets, indices) if i.numel() > 0], dim=0
        )

        target_xs = target_points[:, : target_points.shape[1] // 2]
        ys = target_points[:, target_points.shape[1] // 2 :].transpose(1, 0)
        valid_xs = target_xs >= 0
        if self.visibility_aware_curve_loss:
            y_min = torch.minimum(target_lowers, target_uppers)
            y_max = torch.maximum(target_lowers, target_uppers)
            visibility_mask = (ys.transpose(1, 0) >= y_min[:, None]) & (
                ys.transpose(1, 0) <= y_max[:, None]
            )
            valid_xs = valid_xs & visibility_mask

        denom = torch.clamp(torch.sum(valid_xs, dim=1, dtype=torch.float32), min=1.0)
        weights = (torch.sum(valid_xs, dtype=torch.float32) / denom) ** 0.5
        weights = weights / torch.clamp(torch.max(weights), min=1e-6)

        pred_xs = (
            src_polys[:, 0] / (ys - src_polys[:, 1]) ** 2
            + src_polys[:, 2] / (ys - src_polys[:, 1])
            + src_polys[:, 3]
            + src_polys[:, 4] * ys
            - src_polys[:, 5]
        )
        pred_xs = (pred_xs * weights).transpose(1, 0)
        weighted_target_xs = (target_xs.transpose(1, 0) * weights).transpose(1, 0)

        loss_lowers = F.l1_loss(src_lowers, target_lowers, reduction="none")
        loss_uppers = F.l1_loss(src_uppers, target_uppers, reduction="none")
        if bool(valid_xs.any()):
            loss_polys = F.l1_loss(
                pred_xs[valid_xs], weighted_target_xs[valid_xs], reduction="none"
            )
            curve_sum = loss_polys.sum()
        else:
            curve_sum = pred_xs.sum() * 0.0

        return {
            "loss_lowers": loss_lowers.sum() / num_curves,
            "loss_uppers": loss_uppers.sum() / num_curves,
            "loss_curves": curve_sum / num_curves,
        }

    def loss_scene_exist(self, outputs, targets, indices, num_curves):
        if "pred_exist_logits" not in outputs:
            raise KeyError("enable_scene_exist_head=True but pred_exist_logits is missing")
        logits = outputs["pred_exist_logits"].reshape(-1)
        target_exist = torch.as_tensor(
            [1.0 if tgt.shape[0] > 0 else 0.0 for tgt in targets],
            dtype=logits.dtype,
            device=logits.device,
        )
        per_sample = F.binary_cross_entropy_with_logits(logits, target_exist, reduction="none")
        weights = torch.where(
            target_exist < 0.5,
            torch.full_like(target_exist, self.scene_negative_weight),
            torch.ones_like(target_exist),
        )
        loss = (per_sample * weights).sum() / weights.sum().clamp_min(1.0)
        with torch.no_grad():
            pred = (torch.sigmoid(logits) >= 0.5).to(target_exist.dtype)
            acc = (pred == target_exist).float().mean() * 100.0
            neg_mask = target_exist < 0.5
            if bool(neg_mask.any()):
                neg_error = 100.0 - (
                    (pred[neg_mask] == target_exist[neg_mask]).float().mean() * 100.0
                )
            else:
                neg_error = logits.sum() * 0.0
        return {
            "loss_scene_exist": loss,
            "scene_exist_error": 100.0 - acc,
            "scene_negative_error": neg_error,
        }

    @staticmethod
    def _get_src_permutation_idx(indices, device):
        nonempty = [(i, src) for i, (src, _) in enumerate(indices) if src.numel() > 0]
        if not nonempty:
            empty = torch.empty(0, dtype=torch.int64, device=device)
            return empty, empty
        batch_idx = torch.cat(
            [torch.full_like(src, i, device=device) for i, src in nonempty], dim=0
        )
        src_idx = torch.cat([src.to(device) for _, src in nonempty], dim=0)
        return batch_idx, src_idx

    @staticmethod
    def _get_tgt_permutation_idx(indices, device):
        nonempty = [(i, tgt) for i, (_, tgt) in enumerate(indices) if tgt.numel() > 0]
        if not nonempty:
            empty = torch.empty(0, dtype=torch.int64, device=device)
            return empty, empty
        batch_idx = torch.cat(
            [torch.full_like(tgt, i, device=device) for i, tgt in nonempty], dim=0
        )
        tgt_idx = torch.cat([tgt.to(device) for _, tgt in nonempty], dim=0)
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_curves, **kwargs):
        loss_map = {
            "labels": self.loss_labels,
            "cardinality": self.loss_cardinality,
            "curves": self.loss_curves,
            "scene_exist": self.loss_scene_exist,
        }
        if loss not in loss_map:
            raise ValueError(f"Unknown loss: {loss}")
        return loss_map[loss](outputs, targets, indices, num_curves, **kwargs)

    def forward(self, outputs, targets):
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}
        indices = self.matcher(outputs_without_aux, targets)

        num_curves = sum(tgt.shape[0] for tgt in targets)
        num_curves = torch.as_tensor(
            [num_curves], dtype=torch.float, device=next(iter(outputs.values())).device
        )
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_curves)
        num_curves = torch.clamp(num_curves / get_world_size(), min=1).item()

        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_curves))

        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                aux_indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    if loss in {"masks", "scene_exist"}:
                        continue
                    kwargs = {"log": False} if loss == "labels" else {}
                    l_dict = self.get_loss(
                        loss, aux_outputs, targets, aux_indices, num_curves, **kwargs
                    )
                    losses.update({k + f"_{i}": v for k, v in l_dict.items()})

        return losses, indices
