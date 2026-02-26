# -*- coding: utf-8 -*-
"""
雀魂游戏状态识别模型 - 推理模块
从 train.py 提取的模型定义和推理接口。

输出：
  1. 分类 - 游戏状态 (status_active: 进行中/结算)
  2. 检测 - UI控件位置+类别 (8 classes + background)
     btn_chi, btn_pon, btn_kan, btn_hu, btn_riichi, btn_pass,
     tile_trigger, choice_candidate
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# ─────────────────────────────────────────
#  路径配置（相对于项目根目录）
# ─────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

MODEL_DIR = os.path.join(_PROJECT_ROOT, "model", "status-viewer")
DEFAULT_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")

# ─────────────────────────────────────────
#  常量
# ─────────────────────────────────────────
NUM_DET_CLASSES = 9    # 0=background + 8 检测类别

LAMBDA_STATE = 0.5     # 状态分类损失权重（训练用，推理时不需要但保留以兼容）

STATE_MAP = {'进行中': 0, '结算/动画': 1}
INV_STATE_MAP = {v: k for k, v in STATE_MAP.items()}

ACTION_LABEL_MAP = {
    "btn_chi": 1,
    "btn_pon": 2,
    "btn_kan": 3,
    "btn_hu": 4,
    "btn_riichi": 5,
    "btn_pass": 6,
    "tile_trigger": 7,
    "choice_candidate": 8,
}
INV_ACTION_MAP = {v: k for k, v in ACTION_LABEL_MAP.items()}


# ─────────────────────────────────────────
#  多任务模型
# ─────────────────────────────────────────
class MultiTaskMahjongModel(nn.Module):
    """
    Faster R-CNN (ResNet-50 FPN) + 状态分类头。
    共享 Backbone，一次前向传播同时完成检测和状态分类。
    """

    def __init__(self, num_detection_classes: int):
        super().__init__()

        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        self.detector = fasterrcnn_resnet50_fpn(weights=weights)

        # 替换检测头（num_detection_classes 包含 background）
        in_features = self.detector.roi_heads.box_predictor.cls_score.in_features
        self.detector.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_detection_classes)

        # FPN 每层输出 256 通道
        backbone_channels = 256
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_state = nn.Linear(backbone_channels, 2)  # 进行中 / 结算

    def _cls_forward(self, features):
        """从 FPN 最后一级特征提取全局向量，输入分类头。"""
        last_key = list(features.keys())[-1]
        x = self.avg_pool(features[last_key])
        x = x.flatten(1)
        return self.fc_state(x)

    def forward(self, images, targets=None):
        original_image_sizes = [(img.shape[-2], img.shape[-1]) for img in images]

        images, targets = self.detector.transform(images, targets)
        features = self.detector.backbone(images.tensors)
        state_logits = self._cls_forward(features)

        proposals, proposal_losses = self.detector.rpn(images, features, targets)
        detections, detector_losses = self.detector.roi_heads(
            features, proposals, images.image_sizes, targets
        )

        if self.training:
            gt_state = torch.stack([t["state_cls"] for t in targets])
            loss_state = F.cross_entropy(state_logits, gt_state)
            losses = {}
            losses.update(detector_losses)
            losses.update(proposal_losses)
            losses["loss_state"] = LAMBDA_STATE * loss_state
            return losses
        else:
            detections = self.detector.transform.postprocess(
                detections, images.image_sizes, original_image_sizes
            )
            return detections, state_logits


# ─────────────────────────────────────────
#  推理接口
# ─────────────────────────────────────────
def predict(model, img_input, device, det_threshold: float = 0.5):
    """
    输入一张截图（路径或 PIL.Image），输出游戏状态和检测结果。

    返回示例:
    {
        "status_active": True,
        "state": "进行中",
        "actions": [
            {"label": "btn_riichi", "bbox": [x1, y1, x2, y2], "score": 0.93},
            ...
        ]
    }
    """
    model.eval()

    if isinstance(img_input, str):
        img = Image.open(img_input).convert("RGB")
    else:
        img = img_input.convert("RGB")

    img_t = T.ToTensor()(img).to(device)

    with torch.no_grad():
        detections, state_logits = model([img_t])

    state_pred = state_logits.argmax(1).item()
    result = {
        "status_active": state_pred == 0,
        "state": INV_STATE_MAP.get(state_pred, "未知"),
        "actions": [],
    }

    det = detections[0]
    for box, lbl, score in zip(det["boxes"], det["labels"], det["scores"]):
        if score.item() < det_threshold:
            continue
        result["actions"].append({
            "label": INV_ACTION_MAP.get(lbl.item(), f"cls{lbl.item()}"),
            "bbox": [round(v, 1) for v in box.cpu().tolist()],
            "score": round(score.item(), 3),
        })

    return result


def load_status_model(model_path: str | None = None, device=None):
    """
    加载状态识别模型的便捷函数。
    
    Args:
        model_path: 模型权重路径，默认使用 model/status-viewer/best_model.pth
        device: torch.device，默认自动选择 cuda/cpu
    
    Returns:
        (model, device) 元组
    """
    if model_path is None:
        model_path = DEFAULT_MODEL_PATH
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"状态模型未找到: {model_path}")

    model = MultiTaskMahjongModel(NUM_DET_CLASSES).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model, device
