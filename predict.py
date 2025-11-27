from ultralytics import YOLO
import os

# 加载模型
#model = YOLO("F:/mai/feature_extract/YOLOV11/runs/obb/train13/weights/best.pt")#fdnet-n
#model = YOLO("F:/mai/feature_extract/YOLOV11/runs/obb/train16/weights/best.pt")#fdnet-s
#model = YOLO("F:/mai/feature_extract/YOLOV11/runs/obb/train8/weights/best.pt")#11
#model = YOLO("F:/mai/feature_extract/YOLOV11/runs/obb/train15/weights/best.pt")#8
model = YOLO("F:/mai/feature_extract/YOLOV11/runs/detect/train15/weights/best.pt")

# 批量预测并保存结果
results = model.predict(
    #source="F:/mai/feature_extract/YOLOV11/predict",
    source = "F:/mai/feature_extract/YOLOV11_orgin/predict",
    save=True,
    save_txt=False,
    save_conf=True,
    #project="F:/mai/feature_extract/YOLOV11/results/yolo11",
    project = "F:/mai/feature_extract/yolov13-main/results/yolov11-fdnet",
    name="",
    exist_ok=True,
    show_labels=True,  # 隐藏类别标签
    conf = 0.30,
    show_conf=True,     # 隐藏置信度
)
model.predict()
print("所有处理完成！")

# source = "F:/mai/feature_extract/YOLOV11_orgin/predict",
# save = True,
# save_txt = False,
# save_conf = True,
# project = "F:/mai/feature_extract/yolov13-main/results/yolov13",
# name = "",
# exist_ok = True,
# conf = 0.3,
# show_labels = True,  # 隐藏类别标签
# show_conf = False,  # 隐藏置信度
