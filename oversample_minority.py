import os, glob, random, shutil
import cv2
import numpy as np
from pathlib import Path
import albumentations as A

DATASET_DIR = "archive"
IMAGES_DIR = os.path.join(DATASET_DIR, "images", "train")
LABELS_DIR = os.path.join(DATASET_DIR, "labels", "train")

TARGET_PER_CLASS = 2000   
SEED = 42
random.seed(SEED)

# augmentations 
aug = A.Compose([
    A.OneOf([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.Rotate(limit=25, p=0.6),
    ], p=0.8),
    A.OneOf([
        A.RandomBrightnessContrast(p=0.7),
        A.HueSaturationValue(p=0.6),
    ], p=0.6),
    A.OneOf([
        A.Blur(blur_limit=3, p=0.3),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
    ], p=0.3),
    A.ShiftScaleRotate(shift_limit=0.06, scale_limit=0.1, rotate_limit=15, p=0.5),
], bbox_params=A.BboxParams(format='yolo', label_fields=['category_ids']))


def parse_label_file(lbl_path):
    with open(lbl_path, "r") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]
    bboxes = []
    classes = []
    for l in lines:
        cls, cx, cy, w, h = l.split()
        bboxes.append([float(cx), float(cy), float(w), float(h)])
        classes.append(int(cls))
    return bboxes, classes

def save_label_file(lbl_path, boxes, classes):
    with open(lbl_path, "w") as f:
        for c, b in zip(classes, boxes):
            cx, cy, w, h = b
            f.write(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

# coleta rótulos por classe
class_index = {}
all_lbls = glob.glob(os.path.join(LABELS_DIR, "*.txt"))
for lbl in all_lbls:
    bboxes, classes = parse_label_file(lbl)

    unique_classes = set(classes)
    for c in unique_classes:
        class_index.setdefault(c, []).append(lbl)

print("Contagem inicial por classe:")
for c, items in class_index.items():
    print(c, len(items))

# função para gerar um novo par imagem+label a partir de um par existente
def augment_and_save(img_path, lbl_path, out_img_path, out_lbl_path, n_tries=3):
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    bboxes, classes = parse_label_file(lbl_path)
    if not bboxes:
        return False
    # Albumentations espera bbox como [x_center,y_center,w,h] em 'yolo'
    for _ in range(n_tries):
        try:
            transformed = aug(image=img, bboxes=bboxes, category_ids=classes)
            img_t = transformed['image']
            boxes_t = transformed['bboxes']
            classes_t = transformed['category_ids']
            # salvando imagem e label
            cv2.imwrite(out_img_path, img_t)
            save_label_file(out_lbl_path, boxes_t, classes_t)
            return True
        except Exception as e:
            continue
    return False

# oversample por classe
next_id = 0

existing_images = glob.glob(os.path.join(IMAGES_DIR, "*"))
existing_basenames = set(Path(p).stem for p in existing_images)
while True:
    # computa quantidades atuais
    counts = {c: len(v) for c, v in class_index.items()}
    need = {c: max(0, TARGET_PER_CLASS - counts.get(c, 0)) for c in class_index.keys()}
    if all(v <= 0 for v in need.values()):
        break
    # para cada classe que precisa, sorteia uma imagem dessa classe e gera augmentações
    for c, n_needed in need.items():
        if n_needed <= 0:
            continue
        src_lbl = random.choice(class_index[c])
        base = Path(src_lbl).stem
        # detectar imagem correspondente
        for ext in [".jpg", ".png", ".jpeg"]:
            src_img = os.path.join(IMAGES_DIR, base + ext)
            if os.path.exists(src_img):
                break
        if not os.path.exists(src_img):
            continue
        # criar novo nome único
        while True:
            new_name = f"aug_{c}_{next_id:06d}"
            next_id += 1
            if new_name not in existing_basenames:
                existing_basenames.add(new_name)
                break
        out_img = os.path.join(IMAGES_DIR, new_name + ".jpg")
        out_lbl = os.path.join(LABELS_DIR, new_name + ".txt")
        ok = augment_and_save(src_img, src_lbl, out_img, out_lbl)
        if ok:
            class_index[c].append(out_lbl)
        else:
            continue

print("Oversampling concluído. Novas contagens:")
for c, items in class_index.items():
    print(c, len(items))
