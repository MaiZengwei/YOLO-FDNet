# ultralytics/utils/results.py
import torch


class DetectionResult:
    """
    封装检测结果的类
    Args:
        boxes: 边界框 (N, 4) 或旋转框 (N, 5) 或多边形 (N, 8)
        scores: 置信度分数 (N,)
        cls: 类别索引 (N,)
        orig_shape: 原始图像形状 (H, W)
    """

    def __init__(self, boxes, scores, cls, orig_shape):
        self.boxes = boxes  # 边界框
        self.scores = scores  # 置信度分数
        self.cls = cls  # 类别索引
        self.orig_shape = orig_shape  # 原始图像形状

    def __len__(self):
        return len(self.boxes)

    def cpu(self):
        """将所有张量移到CPU"""
        self.boxes = self.boxes.cpu()
        self.scores = self.scores.cpu()
        self.cls = self.cls.cpu()
        return self

    def numpy(self):
        """将所有张量转换为numpy数组"""
        return DetectionResult(
            self.boxes.numpy() if isinstance(self.boxes, torch.Tensor) else self.boxes,
            self.scores.numpy() if isinstance(self.scores, torch.Tensor) else self.scores,
            self.cls.numpy() if isinstance(self.cls, torch.Tensor) else self.cls,
            self.orig_shape
        )