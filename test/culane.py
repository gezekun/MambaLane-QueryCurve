import numpy as np
import os
import cv2
import time
import torch.nn.functional as F
import torch
from torch import nn
from tqdm import tqdm
from config import system_configs

from utils import crop_image, normalize_
import matplotlib.pyplot as plt

from sample.vis import *

COLORS = [[0.000, 0.447, 0.741], [0.850, 0.325, 0.098], [0.929, 0.694, 0.125],
          [0.494, 0.184, 0.556], [0.466, 0.674, 0.188], [0.301, 0.745, 0.933]]

RED = (0, 0, 255)
GREEN = (0, 255, 0)
BLUE = (255, 0, 0)

DARK_GREEN = (115, 181, 34)
YELLOW = (0, 255, 255)
ORANGE = (0, 165, 255)
PURPLE = (255, 0, 255)
PLUM = (255, 187, 255)
PINK = (180, 105, 255)
CYAN = (255, 128, 0)
CORAL = (86, 114, 255)

CHOCOLATE = (30, 105, 210)
PEACHPUFF = (185, 218, 255)
STATEGRAY = (255, 226, 198)

GT_COLOR = [PINK, CYAN, ORANGE, YELLOW, BLUE]
PRED_COLOR = [CORAL, GREEN, DARK_GREEN, PLUM, CHOCOLATE, PEACHPUFF, STATEGRAY]


# --- Ported from BezierLaneNet utils.py ---
def lane_pruning(existence, existence_conf, max_lane):
    # Prune lanes based on confidence (a max number constrain for lanes in an image)
    # While the number of detected lanes > max_lane
    while (existence.sum(dim=1) > max_lane).sum() > 0:
        # Find indices where we have too many lanes AND the confidence is the minimum among existing ones
        # We set conf to > 1.0 so it won't be picked as min again
        indices = (existence.sum(dim=1, keepdim=True) > max_lane).expand_as(existence) * \
                  (existence_conf == existence_conf.min(dim=1, keepdim=True).values)
        existence[indices] = 0
        existence_conf[indices] = 1.1  # So we can keep using min logic
    return existence, existence_conf


# ------------------------------------------

class PostProcess(nn.Module):
    def __init__(
        self,
        conf_threshold=0.95,
        max_lane=4,
        scene_calibration_mode="none",
        scene_calibration_alpha=1.0,
    ):
        super().__init__()
        self.conf_threshold = float(conf_threshold)
        self.max_lane = int(max_lane)
        self.scene_calibration_mode = str(scene_calibration_mode).lower()
        self.scene_calibration_alpha = float(scene_calibration_alpha)

    @torch.no_grad()
    def score_outputs(self, outputs):
        lane_scores = F.softmax(outputs["pred_logits"], -1)[..., 1]
        scene_prob = None
        calibrated_scores = lane_scores
        if self.scene_calibration_mode == "soft":
            if "pred_exist_logits" not in outputs:
                raise KeyError(
                    "scene_calibration_mode=soft requires pred_exist_logits in model outputs"
                )
            scene_prob = torch.sigmoid(outputs["pred_exist_logits"]).reshape(-1)
            calibrated_scores = lane_scores * scene_prob[:, None].pow(
                self.scene_calibration_alpha
            )
        return lane_scores, calibrated_scores, scene_prob

    @torch.no_grad()
    def forward(self, outputs, target_sizes, return_details=False):
        out_curves = outputs["pred_curves"]
        assert outputs["pred_logits"].shape[0] == target_sizes.shape[0]
        assert target_sizes.shape[1] == 2

        raw_scores, lane_scores, scene_prob = self.score_outputs(outputs)
        existence = lane_scores > self.conf_threshold
        if self.max_lane > 0:
            scores_for_pruning = lane_scores.clone()
            scores_for_pruning[~existence] = 999.0
            existence, _ = lane_pruning(existence, scores_for_pruning, self.max_lane)

        labels = existence.long()
        results = torch.cat([labels.unsqueeze(-1).float(), out_curves], dim=-1)
        if return_details:
            return {
                "results": results,
                "raw_scores": raw_scores,
                "calibrated_scores": lane_scores,
                "scene_prob": scene_prob,
            }
        return results


def kp_detection(
        db,
        nnet,
        result_dir,
        debug=False,
        evaluator=None,
        repeat=1,
        isEncAttn=False,
        isDecAttn=False,
        fast: bool = False,
        workers: int = 4,
        amp: bool = False,
):
    if db.split != "train":
        db_inds = db.db_inds if debug else db.db_inds
    else:
        db_inds = db.db_inds[:100] if debug else db.db_inds
    num_images = db_inds.size
    # num_images = 19
    multi_scales = db.configs["test_scales"]
    input_size = db.configs["input_size"]  # [h w]

    postprocessors = {
        "curves": PostProcess(
            conf_threshold=float(system_configs.full.get("culane_conf_threshold", 0.95)),
            max_lane=int(system_configs.full.get("culane_max_lanes", 4)),
            scene_calibration_mode=system_configs.full.get("scene_calibration_mode", "none"),
            scene_calibration_alpha=float(
                system_configs.full.get("scene_calibration_alpha", 1.0)
            ),
        )
    }
    print(
        "[postprocess] threshold={} max_lanes={} scene_mode={} alpha={}".format(
            postprocessors["curves"].conf_threshold,
            postprocessors["curves"].max_lane,
            postprocessors["curves"].scene_calibration_mode,
            postprocessors["curves"].scene_calibration_alpha,
        )
    )

    if fast and (not debug):
        from test.fast_infer import FastTestOptions, kp_detection_fast

        opts = FastTestOptions(batch_size=max(1, int(repeat)), workers=workers, amp=amp)
        kp_detection_fast(
            db=db,
            nnet=nnet,
            evaluator=evaluator,
            result_dir=result_dir,
            postprocessors=postprocessors,
            db_inds=db_inds,
            input_size=input_size,
            options=opts,
            desc="locating kps",
        )

        if (not debug) and evaluator is not None:
            result_dir = os.path.join(result_dir, f"iter_{system_configs.snapshot_name}")
            result_dir = os.path.join(result_dir, f"{db.split}")
            evaluator.eval(label=system_configs.snapshot_name)
        return 0

    for ind in tqdm(range(0, num_images), ncols=67, desc="locating kps"):
        db_ind = db_inds[ind]
        image_file = db.image_file(db_ind)
        image = cv2.imread(image_file)
        raw_img = image.copy()
        raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        height, width = image.shape[0:2]

        for scale in multi_scales:
            images = np.zeros((1, 3, input_size[0], input_size[1]), dtype=np.float32)
            masks = np.ones((1, 1, input_size[0], input_size[1]), dtype=np.float32)
            orig_target_sizes = torch.tensor(input_size).unsqueeze(0).cuda()
            pad_image = image.copy()
            pad_mask = np.zeros((height, width, 1), dtype=np.float32)
            resized_image = cv2.resize(pad_image, (input_size[1], input_size[0]))
            resized_mask = cv2.resize(pad_mask, (input_size[1], input_size[0]))
            masks[0][0] = resized_mask.squeeze()
            resized_image = resized_image / 255.
            normalize_(resized_image, db.mean, db.std)
            resized_image = resized_image.transpose(2, 0, 1)
            images[0] = resized_image
            images = torch.from_numpy(images).cuda(non_blocking=True)
            masks = torch.from_numpy(masks).cuda(non_blocking=True)

            # seeking better FPS performance
            images = images.repeat(repeat, 1, 1, 1).cuda(non_blocking=True)
            masks = masks.repeat(repeat, 1, 1, 1).cuda(non_blocking=True)
            # below codes are used for drawing attention maps
            conv_features, enc_attn_weights, dec_attn_weights = [], [], []
            if isDecAttn or isEncAttn:
                hooks = []

                # feature map hook (works for LSTR ResNet; may be unavailable for other backbones)
                has_conv_hook = False
                if hasattr(nnet.model.module, 'layer4'):
                    hooks.append(
                        nnet.model.module.layer4[-1].register_forward_hook(
                            lambda self, input, output: conv_features.append(output)
                        )
                    )
                    has_conv_hook = True

                # if we can't capture conv features, attention visualizations cannot be rendered safely
                if not has_conv_hook:
                    isEncAttn = False
                    isDecAttn = False

                # encoder attention (Transformer only; Mamba encoder has no attention maps)
                if isEncAttn:
                    enc = getattr(getattr(nnet.model.module, 'transformer', None), 'encoder', None)
                    last_layer = None
                    if enc is not None and hasattr(enc, 'layers') and len(enc.layers) > 0:
                        last_layer = enc.layers[-1]
                    if last_layer is not None and hasattr(last_layer, 'self_attn'):
                        hooks.append(
                            last_layer.self_attn.register_forward_hook(
                                lambda self, input, output: enc_attn_weights.append(output[1])
                            )
                        )
                    else:
                        isEncAttn = False

                # decoder attention (Transformer decoder exists for both LSTR and LSTR_MAMBA)
                if isDecAttn:
                    dec = getattr(getattr(nnet.model.module, 'transformer', None), 'decoder', None)
                    last_layer = None
                    if dec is not None and hasattr(dec, 'layers') and len(dec.layers) > 0:
                        last_layer = dec.layers[-1]
                    if last_layer is not None and hasattr(last_layer, 'multihead_attn'):
                        hooks.append(
                            last_layer.multihead_attn.register_forward_hook(
                                lambda self, input, output: dec_attn_weights.append(output[1])
                            )
                        )
                    else:
                        isDecAttn = False

            torch.cuda.synchronize(0)  # 0 is the GPU id
            t0 = time.time()
            outputs, weights = nnet.test([images, masks])
            torch.cuda.synchronize(0)  # 0 is the GPU id
            t = time.time() - t0

            # below codes are used for drawing attention maps
            if isDecAttn or isEncAttn:
                for hook in hooks:
                    hook.remove()
                if len(conv_features) > 0:
                    conv_features = conv_features[0]
                if len(enc_attn_weights) > 0:
                    enc_attn_weights = enc_attn_weights[0]
                if len(dec_attn_weights) > 0:
                    dec_attn_weights = dec_attn_weights[0]

            results = postprocessors['curves'](outputs, orig_target_sizes)

            if evaluator is not None:
                evaluator.add_prediction(ind, results.cpu().numpy(), t / repeat)

        if debug:
            img_lst = image_file.split('/')
            lane_debug_dir = os.path.join(result_dir, "lane_debug")
            if not os.path.exists(lane_debug_dir):
                os.makedirs(lane_debug_dir)

            # # Draw dec attn
            if isDecAttn:
                h, w = conv_features.shape[-2:]
                keep = results[0, :, 0].cpu() == 1.
                fig, axs = plt.subplots(ncols=keep.nonzero().shape[0] + 1, nrows=2, figsize=(44, 14))
                # print(keep.nonzero().shape[0], image_file)
                # colors = COLORS * 100
                for idx, ax_i in zip(keep.nonzero(), axs.T):
                    ax = ax_i[0]
                    ax.imshow(dec_attn_weights[0, idx].view(h, w).cpu())
                    ax.axis('off')
                    ax.set_title('query id: [{}]'.format(idx))
                    ax = ax_i[1]
                    preds = db.draw_annotation(ind, pred=results[0][idx].cpu().numpy(), cls_pred=None, img=raw_img)
                    ax.imshow(preds)
                    ax.axis('off')
                fig.tight_layout()
                img_path = os.path.join(lane_debug_dir, 'decAttn_{}_{}_{}.jpg'.format(
                    img_lst[-3], img_lst[-2], os.path.basename(image_file[:-4])))
                plt.savefig(img_path)
                plt.close(fig)

            # # Draw enc attn
            if isEncAttn:
                img_dir = os.path.join(lane_debug_dir, '{}_{}_{}'.format(
                    img_lst[-3], img_lst[-2], os.path.basename(image_file[:-4])))
                if not os.path.exists(img_dir):
                    os.makedirs(img_dir)
                f_map = conv_features
                # print('encoder attention: {}'.format(enc_attn_weights[0].shape))
                # print('feature map: {}'.format(f_map.shape))
                shape = f_map.shape[-2:]
                image_height, image_width, _ = raw_img.shape
                sattn = enc_attn_weights[0].reshape(shape + shape).cpu()
                _, label, _ = db.__getitem__(ind)  # 4, 115
                # print(db.max_points)  # 56
                for i, lane in enumerate(label):
                    if lane[0] == 0:  # Skip invalid lanes
                        continue
                    lane = lane[3:]  # remove conf, upper and lower positions
                    xs = lane[:len(lane) // 2]
                    ys = lane[len(lane) // 2:]
                    ys = ys[xs >= 0]
                    xs = xs[xs >= 0]
                    # norm_idxs = zip(ys, xs)
                    idxs = np.stack([ys * image_height, xs * image_width], axis=-1)
                    attn_idxs = np.stack([ys * shape[0], xs * shape[1]], axis=-1)

                    for idx_o, idx, num in zip(idxs, attn_idxs, range(xs.shape[0])):
                        fig, axs = plt.subplots(ncols=1, nrows=2, figsize=(20, 14))
                        ax_i = axs.T
                        ax = ax_i[0]
                        ax.imshow(sattn[..., int(idx[0]), int(idx[1])], cmap='cividis', interpolation='nearest')
                        ax.axis('off')
                        ax.set_title('{}'.format(idx_o.astype(int)))
                        ax = ax_i[1]
                        ax.imshow(raw_img)
                        ax.add_patch(plt.Circle((int(idx_o[1]), int(idx_o[0])), color='r', radius=16))
                        ax.axis('off')
                        fig.tight_layout()

                        img_path = os.path.join(img_dir, 'encAttn_lane{}_{}_{}.jpg'.format(
                            i, num, idx_o.astype(int)))
                        plt.savefig(img_path)
                        plt.close(fig)

            if not isEncAttn and not isDecAttn:
                preds = db.draw_annotation(ind, pred=results[0].cpu().numpy(), cls_pred=None, img=image)
                cv2.imwrite(os.path.join(lane_debug_dir, img_lst[-3] + '_'
                                         + img_lst[-2] + '_'
                                         + os.path.basename(image_file[:-4]) + '.jpg'), preds)

    if not debug:
        exp_name = 'culane'
        evaluator.exp_name = exp_name
        evaluator.eval(label='{}'.format(os.path.basename(exp_name)))

    return 0


def testing(
        db,
        nnet,
        result_dir,
        debug=False,
        evaluator=None,
        repeat=1,
        debugEnc=False,
        debugDec=False,
        fast: bool = False,
        workers: int = 4,
        amp: bool = False,
):
    return globals()[system_configs.sampling_function](
        db,
        nnet,
        result_dir,
        debug=debug,
        evaluator=evaluator,
        repeat=repeat,
        isEncAttn=debugEnc,
        isDecAttn=debugDec,
        fast=fast,
        workers=workers,
        amp=amp,
    )