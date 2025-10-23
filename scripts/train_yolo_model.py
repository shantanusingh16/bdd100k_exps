import os
import yaml
import ultralytics
import glob
from ultralytics import YOLO

    
def check_config(cfg_path):
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)
    # Check for required keys
    required_keys = ['path', 'train', 'val', 'names']
    for key in required_keys:
        if key not in cfg:
            raise ValueError(f"Missing required key: {key}")
    
    for split in ['train', 'val']:
        split_path = cfg[split]
        if not split_path:
            raise ValueError(f"'{split}' path is empty.")
        image_dir = os.path.join(cfg['path'], split_path)
        if not os.path.exists(image_dir):
            raise ValueError(f"Path for '{split}' does not exist: {image_dir}")
        
        label_dir = os.path.join(cfg['path'], 'labels', os.path.basename(split_path))
        if not os.path.exists(label_dir):
            raise ValueError(f"Path for '{split}' labels does not exist: {label_dir}")

        image_fps = glob.glob(os.path.join(image_dir, "*.jpg"), recursive=True)
        print(f"Found {len(image_fps)} images in {image_dir} for '{split}' set.")

        label_fps = [os.path.join(label_dir, 
                                  os.path.splitext(os.path.basename(f))[0] + '.txt') for f in image_fps]
        missing_count = 0
        for f in label_fps:
            if not os.path.exists(f):
                print(f"Label file is missing in {label_dir} for '{split}': {f}")
                missing_count += 1
        if missing_count > 0:
            print(f"{missing_count} label files are missing in {label_dir} for '{split}' set.")
    print("Config file is valid.")


def main(cfg_path, model_path):
    check_config(cfg_path)

    # Load a YOLOv11 model
    model = YOLO(model_path)  # load a pretrained model (recommended for training)

    # Train the model on a dataset for 100 epochs
    model.train(data=cfg_path, epochs=100, imgsz=640, batch=8)

    # Evaluate the model
    metrics = model.val(data=cfg_path)

    print(
        metrics.box.map,  # map50-95
        metrics.box.map50,  # map50
        metrics.box.map75,  # map75
        metrics.box.maps,  # a list contains map50-95 of each category
    )

    # Save the trained model
    model.save('models/bdd100k_yolov11.pt')


if __name__ == "__main__":
    ultralytics.checks()  # checks environment, hardware, software and ultralytics version (optional)

    cfg_path = 'configs/ultralytics/datasets/bdd100k.yaml'
    model_path = 'yolo11m.pt'
    main(cfg_path, model_path)