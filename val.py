from ultralytics import YOLO

def validate_model():
    # Load the model
    model = YOLO("F:/mai/feature_extract/YOLOV11/yolo11n.pt")

    # Validate the model
    metrics = model.val(data='F:/mai/feature_extract/YOLOV11/ultralytics/cfg/datasets/VOC.yaml')
    print(metrics.box.map)  # mAP50-95

if __name__ == '__main__':
    validate_model()
