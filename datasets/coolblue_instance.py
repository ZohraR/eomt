import json
import logging
from pathlib import Path
from typing import Union, Callable, Optional
from torch.utils.data import DataLoader, Dataset as TorchDataset
from torchvision import tv_tensors
from pycocotools import mask as coco_mask
import torch
from PIL import Image

from datasets.lightning_data_module import LightningDataModule
from datasets.transforms import Transforms


# We map all custom categories to class 0 since classification is irrelevant.
# The base model requires background as the last class (num_classes).
CLASS_MAPPING = {
    1: 0,
    2: 0,
    3: 0,
    4: 0,
    5: 0,
}


MIN_POLYGON_COORDS = 6
logger = logging.getLogger(__name__)

def _validate_rle(rle: dict) -> bool:
    """Check that an RLE dict has the required keys and non-empty counts."""
    return (
        isinstance(rle, dict)
        and "counts" in rle
        and "size" in rle
        and rle.get("counts") not in (None, "", b"", [])
    )


def _validate_polygons(segmentation: list, width: int, height: int) -> tuple[bool, str]:
    """Validate a list-of-polygons segmentation. Returns (is_valid, reason_if_invalid)."""
    if not segmentation:
        return False, "segmentation list is empty"

    for poly in segmentation:
        if not isinstance(poly, (list, tuple)) or len(poly) == 0:
            return False, f"polygon is empty or not a list: {poly!r}"
        if len(poly) < MIN_POLYGON_COORDS:
            return False, (
                f"polygon has only {len(poly)} coordinate values "
                f"(need at least {MIN_POLYGON_COORDS})"
            )
        if len(poly) % 2 != 0:
            return False, f"polygon has an odd number of coordinates: {len(poly)}"

    return True, ""

class CoolblueDataset(TorchDataset):
    def __init__(
        self,
        root_dir: Path,
        split: str,
        transforms: Optional[Callable] = None,
        target_parser: Optional[Callable] = None,
        class_mapping: dict = None,
    ):
        self.transforms = transforms
        self.target_parser = target_parser
        self.class_mapping = class_mapping or {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}

        # We store one list of "records" instead of 5 separate large structures
        self.records = []

        for sub in sorted(Path(root_dir).iterdir()):
            if not sub.is_dir(): continue
            
            img_dir = sub / "rgb"
            splits_dir = sub / "manual_split"
            if not img_dir.exists() or not splits_dir.exists(): continue

            for json_file in sorted(splits_dir.glob(f"{split}_*.json")):
                with open(json_file) as f:
                    data = json.load(f)

                # Temporary map for current file to link annotations to images
                id_to_record_idx = {}
                
                for img_info in data["images"]:
                    fname = Path(img_info["file_name"]).name
                    record = {
                        "info": img_info,
                        "img_dir": img_dir,
                        "annotations": []
                    }
                    id_to_record_idx[img_info["id"]] = len(self.records)
                    self.records.append(record)

                for ann in data.get("annotations", []):
                    if ann["image_id"] in id_to_record_idx:
                        idx = id_to_record_idx[ann["image_id"]]
                        # Store only the necessary bits for the parser
                        self.records[idx]["annotations"].append(ann)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        img_info = record["info"]
        img_filename = Path(img_info["file_name"]).name
        
        # Load image
        img_path = record["img_dir"] / img_filename
        img = tv_tensors.Image(Image.open(img_path).convert("RGB"))

        # Reconstruct the dicts expected by the parser, but only for THIS image
        # This keeps memory usage low because these dicts are destroyed after this call
        local_polygons = {a["id"]: a["segmentation"] for a in record["annotations"]}
        local_labels = {a["id"]: a["category_id"] for a in record["annotations"]}
        local_crowd = {a["id"]: bool(a["iscrowd"]) for a in record["annotations"]}

        masks, labels, is_crowd = self.target_parser(
            polygons_by_id=local_polygons,
            labels_by_id=local_labels,
            is_crowd_by_id=local_crowd,
            width=img.shape[-1],
            height=img.shape[-2],
            class_mapping=self.class_mapping # Pass mapping dynamically
        )

        if not masks:
            target = {
                "masks": tv_tensors.Mask(torch.empty((0, img.shape[-2], img.shape[-1]), dtype=torch.bool)),
                "labels": torch.empty((0,), dtype=torch.long),
                "is_crowd": torch.empty((0,), dtype=torch.bool),
            }
        else:
            target = {
                "masks": tv_tensors.Mask(torch.stack(masks)),
                "labels": torch.tensor(labels, dtype=torch.long),
                "is_crowd": torch.tensor(is_crowd, dtype=torch.bool),
            }

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target


class CoolblueInstance(LightningDataModule):
    def __init__(
        self,
        path,
        num_workers: int = 4,
        batch_size: int = 4,
        img_size: tuple[int, int] = (640, 640),
        num_classes: int = 80,
        color_jitter_enabled=False,
        scale_range=(0.1, 2.0),
        check_empty_targets=True,
    ) -> None:
        super().__init__(
            path=path,
            batch_size=batch_size,
            num_workers=num_workers,
            num_classes=num_classes,
            img_size=img_size,
            check_empty_targets=check_empty_targets,
        )
        self.save_hyperparameters(ignore=["_class_path"])

        self.transforms = Transforms(
            img_size=img_size,
            color_jitter_enabled=color_jitter_enabled,
            scale_range=scale_range,
        )

    @staticmethod
    def target_parser(
        polygons_by_id: dict[int, list[list[float]]],
        labels_by_id: dict[int, int],
        is_crowd_by_id: dict[int, bool],
        width: int,
        height: int,
        **kwargs,
    ):
        masks, labels, is_crowd = [], [], []

        for label_id, cls_id in labels_by_id.items():

            # 1. Unknown category
            if cls_id not in CLASS_MAPPING:
                logger.debug(
                    "Skipping annotation id=%s: category_id=%s not in CLASS_MAPPING.",
                    label_id, cls_id,
                )
                continue

            segmentation = polygons_by_id[label_id]

            # 2. None segmentation
            if segmentation is None:
                logger.warning("Skipping annotation id=%s: segmentation is None.", label_id)
                continue

            try:
                if isinstance(segmentation, dict):
                    # 3. RLE path
                    if not _validate_rle(segmentation):
                        logger.warning(
                            "Skipping annotation id=%s: invalid RLE dict: %s",
                            label_id, segmentation,
                        )
                        continue
                    rle = segmentation

                else:
                    # 4. Polygon path
                    valid, reason = _validate_polygons(segmentation, width, height)
                    if not valid:
                        logger.warning("Skipping annotation id=%s: %s", label_id, reason)
                        continue

                    rles = coco_mask.frPyObjects(segmentation, height, width)
                    rle = coco_mask.merge(rles) if isinstance(rles, list) else rles

                # 5. Zero-area mask
                decoded = coco_mask.decode(rle)
                if decoded.max() == 0:
                    logger.warning(
                        "Skipping annotation id=%s: decoded mask is entirely empty (zero area).",
                        label_id,
                    )
                    continue

                masks.append(tv_tensors.Mask(torch.as_tensor(decoded, dtype=torch.bool)))
                labels.append(CLASS_MAPPING[cls_id])
                is_crowd.append(is_crowd_by_id[label_id])

            except Exception as exc:
                # 6. Catch-all for unexpected errors
                logger.error(
                    "Skipping annotation id=%s due to unexpected error: %s",
                    label_id, exc,
                    exc_info=True,
                )
                continue

        return masks, labels, is_crowd

    def setup(self, stage: Union[str, None] = None) -> LightningDataModule:
        self.train_dataset = CoolblueDataset(
            root_dir=Path(self.path),
            split="train",
            transforms=self.transforms,
            target_parser=self.target_parser,
        )

        self.val_dataset = CoolblueDataset(
            root_dir=Path(self.path),
            split="val",
            transforms=Transforms(img_size=self.img_size, color_jitter_enabled=False, scale_range=(1.0, 1.0)),
            target_parser=self.target_parser,
        )

        return self

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            drop_last=True,
            collate_fn=self.train_collate,
            **self.dataloader_kwargs,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            collate_fn=self.eval_collate,
            **self.dataloader_kwargs,
        )
