# ---------------------------------------------------------------
# © 2025 Mobile Perception Systems Lab at TU/e. All rights reserved.
# Licensed under the MIT License.
#
# Portions of this file are adapted from the Mask2Former repository
# by Facebook, Inc. and its affiliates, used under the Apache 2.0 License.
# ---------------------------------------------------------------


from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.detection import MeanAveragePrecision

from training.mask_classification_loss import MaskClassificationLoss
from training.lightning_module import LightningModule


class MaskClassificationInstance(LightningModule):
    def __init__(
        self,
        network: nn.Module,
        img_size: tuple[int, int],
        num_classes: int,
        attn_mask_annealing_enabled: bool,
        attn_mask_annealing_start_steps: Optional[list[int]] = None,
        attn_mask_annealing_end_steps: Optional[list[int]] = None,
        lr: float = 1e-4,
        llrd: float = 0.8,
        llrd_l2_enabled: bool = True,
        lr_mult: float = 1.0,
        weight_decay: float = 0.05,
        num_points: int = 12544,
        oversample_ratio: float = 3.0,
        importance_sample_ratio: float = 0.75,
        poly_power: float = 0.9,
        warmup_steps: List[int] = [500, 1000],
        no_object_coefficient: float = 0.1,
        mask_coefficient: float = 5.0,
        dice_coefficient: float = 5.0,
        class_coefficient: float = 2.0,
        mask_thresh: float = 0.8,
        overlap_thresh: float = 0.8,
        eval_top_k_instances: int = 100,
        ckpt_path: Optional[str] = None,
        delta_weights: bool = False,
        load_ckpt_class_head: bool = True,
    ):
        super().__init__(
            network=network,
            img_size=img_size,
            num_classes=num_classes,
            attn_mask_annealing_enabled=attn_mask_annealing_enabled,
            attn_mask_annealing_start_steps=attn_mask_annealing_start_steps,
            attn_mask_annealing_end_steps=attn_mask_annealing_end_steps,
            lr=lr,
            llrd=llrd,
            llrd_l2_enabled=llrd_l2_enabled,
            lr_mult=lr_mult,
            weight_decay=weight_decay,
            poly_power=poly_power,
            warmup_steps=warmup_steps,
            ckpt_path=ckpt_path,
            delta_weights=delta_weights,
            load_ckpt_class_head=load_ckpt_class_head,
        )

        self.save_hyperparameters(ignore=["_class_path"])

        self.mask_thresh = mask_thresh
        self.overlap_thresh = overlap_thresh
        self.stuff_classes: List[int] = []
        self.eval_top_k_instances = eval_top_k_instances

        self.criterion = MaskClassificationLoss(
            num_points=num_points,
            oversample_ratio=oversample_ratio,
            importance_sample_ratio=importance_sample_ratio,
            mask_coefficient=mask_coefficient,
            dice_coefficient=dice_coefficient,
            class_coefficient=class_coefficient,
            num_labels=num_classes,
            no_object_coefficient=no_object_coefficient,
        )

        self.init_metrics_instance(self.network.num_blocks + 1 if self.network.masked_attn_enabled else 1)

        # Separate metric tracker for training — only the last layer, updated each step,
        # computed and reset once per epoch in on_train_epoch_end.
        self.train_metrics = MeanAveragePrecision(iou_type="segm")

    # ------------------------------------------------------------------
    # Shared prediction decoder
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _decode_preds_for_image(
        self,
        mask_logits_j: torch.Tensor,   # [N, H, W]
        class_logits_j: torch.Tensor,  # [N, num_classes+1]
    ) -> dict:
        """Decode raw logits for one image into masks/labels/scores dict.

        Uses the same panoptic-style argmax competition applied in eval_step:
        each pixel is exclusively assigned to the single highest-scoring query.
        Segments that lost too many pixels (< overlap_thresh) are discarded.
        """
        scores = class_logits_j.softmax(dim=-1)[:, :-1]  # [N, C]
        labels = (
            torch.arange(scores.shape[-1], device=self.device)
            .unsqueeze(0)
            .repeat(scores.shape[0], 1)
            .flatten(0, 1)
        )

        topk_scores, topk_indices = scores.flatten(0, 1).topk(
            self.eval_top_k_instances, sorted=False
        )
        labels = labels[topk_indices]
        topk_indices = topk_indices // scores.shape[-1]
        mask_logits_j = mask_logits_j[topk_indices]      # [K, H, W]

        # Argmax competition: every pixel belongs to exactly one query
        probs = mask_logits_j.sigmoid()                                       # [K, H, W]
        winner_map = (topk_scores[:, None, None] * probs).argmax(0)          # [H, W]

        orig_masks     = probs >= 0.5
        competed_masks = torch.stack([winner_map == k for k in range(len(probs))], dim=0)
        final_masks    = orig_masks & competed_masks                          # [K, H, W]

        orig_areas  = orig_masks.flatten(1).sum(1).float()
        final_areas = final_masks.flatten(1).sum(1).float()
        keep = (orig_areas > 0) & (
            final_areas / orig_areas.clamp(min=1) >= self.overlap_thresh
        )

        masks       = final_masks[keep]
        labels      = labels[keep]
        topk_scores = topk_scores[keep]

        mask_scores = (
            probs[keep].flatten(1) * masks.float().flatten(1)
        ).sum(1) / (masks.flatten(1).sum(1).float() + 1e-6)
        final_scores = topk_scores * mask_scores

        return dict(masks=masks, labels=labels, scores=final_scores)

    # ------------------------------------------------------------------
    # Eval step (validation + test)
    # ------------------------------------------------------------------

    def eval_step(
        self,
        batch,
        batch_idx=None,
        log_prefix=None,
    ):
        imgs, targets = batch

        img_sizes = [img.shape[-2:] for img in imgs]
        transformed_imgs = self.resize_and_pad_imgs_instance_panoptic(imgs)
        mask_logits_per_layer, class_logits_per_layer = self(transformed_imgs)

        if log_prefix == "val" and len(mask_logits_per_layer) > 0:
            losses = self.criterion(
                masks_queries_logits=mask_logits_per_layer[-1],
                class_queries_logits=class_logits_per_layer[-1],
                targets=targets,
            )
            val_loss = self.criterion.loss_total(losses, lambda *a, **kw: None)
            self.log("val_loss", val_loss, on_epoch=True, prog_bar=True, sync_dist=True)

        for i, (mask_logits, class_logits) in enumerate(
            list(zip(mask_logits_per_layer, class_logits_per_layer))
        ):
            mask_logits = F.interpolate(mask_logits, self.img_size, mode="bilinear")
            mask_logits = self.revert_resize_and_pad_logits_instance_panoptic(
                mask_logits, img_sizes
            )

            preds, targets_ = [], []
            for j in range(len(mask_logits)):
                pred = self._decode_preds_for_image(mask_logits[j], class_logits[j])
                preds.append(pred)
                t_dict = dict(
                        masks=targets[j]["masks"],
                        labels=targets[j]["labels"],
                        iscrowd=targets[j]["is_crowd"],
                    )
                
                if "img_path" in targets[j]:
                    t_dict["img_path"] = targets[j]["img_path"]
                targets_.append(t_dict)

            self.update_metrics_instance(preds, targets, i)

            # Log up to 5 images per validation epoch to WandB
            # if not self.trainer.sanity_checking:
            #     global_img_idx_start = batch_idx * len(imgs)
            #     if global_img_idx_start < 5:
            #         num_to_log = min(5 - global_img_idx_start, len(imgs))
            #         for idx in range(num_to_log):
            #             self.plot_instance(
            #                 imgs[idx], 
            #                 preds[idx], 
            #                 targets_[idx], 
            #                 log_prefix, 
            #                 i, 
            #                 img_idx=global_img_idx_start + idx
            #             )
            if not self.trainer.sanity_checking:
                global_img_idx_start = batch_idx * len(imgs)
                if log_prefix == "test" or global_img_idx_start < len(imgs):
                    num_to_log = len(imgs)
                    for idx in range(num_to_log):
                        if i == len(mask_logits_per_layer) - 1:
                            self.plot_instance(
                                imgs[idx], 
                                preds[idx], 
                                targets_[idx], 
                                log_prefix, 
                                i, 
                                img_idx=global_img_idx_start + idx,
                                img_path=targets_[idx]["img_path"] if log_prefix == "test" else None 
                            )


    def training_step(self, batch, batch_idx):
        imgs, targets = batch

        img_sizes = [img.shape[-2:] for img in imgs]
        transformed_imgs = self.resize_and_pad_imgs_instance_panoptic(imgs)

        # Single forward pass — used for both loss and metrics
        mask_logits_per_block, class_logits_per_block = self(transformed_imgs)

        # ---- Loss (same logic as parent training_step) ----
        losses_all_blocks = {}
        for i, (mask_logits, class_logits) in enumerate(
            list(zip(mask_logits_per_block, class_logits_per_block))
        ):
            losses = self.criterion(
                masks_queries_logits=mask_logits,
                class_queries_logits=class_logits,
                targets=targets,
            )
            block_postfix = self.block_postfix(i)
            losses = {f"{key}{block_postfix}": value for key, value in losses.items()}
            losses_all_blocks |= losses

        total_loss = self.criterion.loss_total(losses_all_blocks, self.log)

        # ---- Training mAP — last layer only, no extra forward pass ----
        ml = mask_logits_per_block[-1].detach()
        cl = class_logits_per_block[-1].detach()

        ml_interp = F.interpolate(ml, self.img_size, mode="bilinear")
        ml_list   = self.revert_resize_and_pad_logits_instance_panoptic(ml_interp, img_sizes)

        preds = [self._decode_preds_for_image(ml_list[j], cl[j]) for j in range(len(ml_list))]
        self.train_metrics.update(preds, targets)

        return total_loss

    def on_train_epoch_end(self):
        results = self.train_metrics.compute()
        self.train_metrics.reset()
        self._log_instance_ap_results(results, "train")

    def on_validation_epoch_end(self):
        self._on_eval_epoch_end_instance("val")

    def on_validation_end(self):
        self._on_eval_end_instance("val")

    def test_step(self, batch, batch_idx):
        return self.eval_step(batch, batch_idx, "test")

    def on_test_epoch_end(self):
        self._on_eval_epoch_end_instance("test")

    def on_test_end(self):
        self._on_eval_end_instance("test")
