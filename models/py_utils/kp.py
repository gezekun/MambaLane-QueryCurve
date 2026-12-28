import os
import sys
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import system_configs
from .detr_loss import SetCriterion
from .matcher import build_matcher
from .misc import reduce_dict
from sample.vis import save_debug_images_boxes


class AELoss(nn.Module):
    def __init__(self,
                 debug_path=None,
                 aux_loss=None,
                 num_classes=None,
                 dec_layers=None):
        super(AELoss, self).__init__()
        self.debug_path = debug_path
        weight_dict = {'loss_ce': 3, 'loss_curves': 5, 'loss_lowers': 2, 'loss_uppers': 2}
        enable_scene = bool(system_configs.full.get('enable_scene_exist_head', False))
        scene_loss_weight = float(system_configs.full.get('scene_loss_weight', 0.0))
        if enable_scene and scene_loss_weight > 0:
            weight_dict['loss_scene_exist'] = scene_loss_weight

        matcher = build_matcher(
            set_cost_class=weight_dict['loss_ce'],
            curves_weight=weight_dict['loss_curves'],
            lower_weight=weight_dict['loss_lowers'],
            upper_weight=weight_dict['loss_uppers'],
        )
        losses = ['labels', 'curves', 'cardinality']
        if enable_scene and scene_loss_weight > 0:
            losses.append('scene_exist')

        if aux_loss:
            aux_weight_dict = {}
            for i in range(dec_layers - 1):
                aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
            weight_dict.update(aux_weight_dict)

        self.criterion = SetCriterion(
            num_classes=num_classes,
            matcher=matcher,
            weight_dict=weight_dict,
            eos_coef=1.0,
            losses=losses,
        )

    def forward(self, iteration, save, viz_split, outputs, targets):
        gt_cluxy = [tgt[0] for tgt in targets[1:]]
        loss_dict, _ = self.criterion(outputs, gt_cluxy)
        weight_dict = self.criterion.weight_dict
        losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

        loss_dict_reduced = reduce_dict(loss_dict)
        loss_dict_reduced_unscaled = {
            f'{k}_unscaled': v for k, v in loss_dict_reduced.items()
        }
        loss_dict_reduced_scaled = {
            k: v * weight_dict[k] for k, v in loss_dict_reduced.items() if k in weight_dict
        }
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())
        loss_value = losses_reduced_scaled.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        if save:
            which_stack = 0
            save_dir = os.path.join(self.debug_path, viz_split)
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            save_name = 'iter_{}_layer_{}'.format(iteration % 5000, which_stack)
            save_path = os.path.join(save_dir, save_name)
            with torch.no_grad():
                gt_viz_inputs = targets[0]
                tgt_labels = [tgt[:, 0].long() for tgt in gt_cluxy]
                pred_labels = outputs['pred_logits'].detach()
                prob = F.softmax(pred_labels, -1)
                scores, pred_labels = prob.max(-1)

                pred_curves = outputs['pred_curves'].detach()
                pred_clua3a2a1a0 = torch.cat([scores.unsqueeze(-1), pred_curves], dim=-1)

                save_debug_images_boxes(
                    gt_viz_inputs,
                    tgt_curves=gt_cluxy,
                    tgt_labels=tgt_labels,
                    pred_curves=pred_clua3a2a1a0,
                    pred_labels=pred_labels,
                    prefix=save_path,
                )

        return (losses, loss_dict_reduced, loss_dict_reduced_unscaled,
                loss_dict_reduced_scaled, loss_value)
