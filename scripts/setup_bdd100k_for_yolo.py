import os
import json
import yaml
import tqdm
import argparse


def setup_bdd100k(src_images_dir, src_labels_dir, yolo_config_fp):
    """
    Set up the BDD100K dataset for YOLO training by organizing images and labels.

    # parent
    # └── datasets
    #     └── bdd100k
    #           ├── images
    #           │   └── train
    #           │   └── val
    #           └── labels
    #               └── train
    #               └── val

    Args:
        images_dir (str): Path to the BDD100K images directory. E.g., 'bdd100k_images_100k/bdd100k/bdd100k/images'.
        labels_dir (str): Path to the BDD100K labels directory. E.g., 'bdd100k_labels_release/bdd100k/labels'.
    """
    if not os.path.exists(src_images_dir):
        raise FileNotFoundError(f"Images directory not found: {src_images_dir}")
    if not os.path.exists(src_labels_dir):
        raise FileNotFoundError(f"Labels directory not found: {src_labels_dir}")
    
    if not os.path.exists(yolo_config_fp):
        raise FileNotFoundError(f"YOLO config file not found: {yolo_config_fp}")

    with open(yolo_config_fp, 'r') as f:
        yolo_config = yaml.safe_load(f)
        target_classes = yolo_config.get('names', [])

    # Create destination directories
    dest_dir = os.path.join(os.getcwd(), 'datasets', 'bdd100k')
    images_dir = os.path.join(dest_dir, 'images')
    labels_dir = os.path.join(dest_dir, 'labels')

    img_width, img_height = 1280, 720  # BDD100K standard dimensions

    for split in ['train', 'val']:
        tgt_images_split_dir = os.path.join(images_dir, split)
        tgt_labels_split_dir = os.path.join(labels_dir, split)
        os.makedirs(tgt_images_split_dir, exist_ok=True)
        os.makedirs(tgt_labels_split_dir, exist_ok=True)

        annotations_file = os.path.join(src_labels_dir, f'bdd100k_labels_images_{split}.json')
        with open(annotations_file, 'r') as f:
            annotations = json.load(f)

        for item in tqdm.tqdm(annotations, desc=f"Processing {split} set"):
            img_name = item['name']
            img_path = os.path.join(src_images_dir, '100k', split, img_name)

            tgt_image_path = os.path.join(tgt_images_split_dir, img_name)
            tgt_label_path = os.path.join(tgt_labels_split_dir, img_name.replace('.jpg', '.txt'))

            # Symlink image to destination
            if os.path.exists(tgt_image_path):
                os.remove(tgt_image_path)
            os.symlink(img_path, tgt_image_path)

            # Create label file
            with open(tgt_label_path, 'w') as lf:
                for obj in item['labels']:
                    # If target_classes is empty, include all classes else filter
                    if (not target_classes) or (obj['category'] in target_classes):
                        bbox = obj['box2d']
                        x_center = (bbox['x1'] + bbox['x2']) / 2 / img_width
                        y_center = (bbox['y1'] + bbox['y2']) / 2 / img_height
                        width = (bbox['x2'] - bbox['x1']) / img_width
                        height = (bbox['y2'] - bbox['y1']) / img_height
                        class_id = target_classes.index(obj['category'])
                        lf.write(f"{class_id} {x_center} {y_center} {width} {height}\n")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set up BDD100K dataset for YOLO training.")
    parser.add_argument("--images_dir", type=str, required=True, 
                        help="Path to BDD100K images directory. E.g., 'bdd100k_images_100k/bdd100k/bdd100k/images'.")
    parser.add_argument("--labels_dir", type=str, required=True, 
                        help="Path to BDD100K labels directory. E.g., 'bdd100k_labels_release/bdd100k/labels'.")
    parser.add_argument("--yolo_config_fp", type=str, default="configs/ultralytics/datasets/bdd100k.yaml", 
                        help="Path to YOLO dataset config file.")
    args = parser.parse_args()

    setup_bdd100k(args.images_dir, args.labels_dir, args.yolo_config_fp)
