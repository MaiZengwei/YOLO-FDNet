from ultralytics import YOLO

def main():
    # Load a model
    model = YOLO("yolo11-obb.yaml")
    # Train the model
    train_results = model.train(
        #data="VOC.yaml",  # path to dataset YAML
        #device="0",  # device to run on, i.e. device=0 or device=0,1,2,3 or device=cpu
        data="DOTAv1.yaml",
        epochs=120,
        batch=2,
        imgsz=1024,
        device="0",
    )
if __name__ == '__main__':
    main()
