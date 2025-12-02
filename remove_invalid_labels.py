import os
import yaml
import glob

# Caminho da pasta principal do dataset
DATASET_DIR = "archive"

# Caminhos
LABEL_DIRS = [
    os.path.join(DATASET_DIR, "labels/train"),
    os.path.join(DATASET_DIR, "labels/val"),
    os.path.join(DATASET_DIR, "labels/test"),
]

IMAGE_DIRS = [
    os.path.join(DATASET_DIR, "images/train"),
    os.path.join(DATASET_DIR, "images/val"),
    os.path.join(DATASET_DIR, "images/test"),
]

DATA_YAML = os.path.join(DATASET_DIR, "data.yaml")


def load_valid_classes():
    """Lê classes válidas do YAML."""
    with open(DATA_YAML, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    valid_classes = list(range(data["nc"]))
    print(f"✔ Classes válidas encontradas no YAML: {valid_classes}\n")
    return valid_classes


def find_image_for_label(label_path, image_dirs):
    """Retorna o caminho da imagem correspondente ao label."""
    base = os.path.splitext(os.path.basename(label_path))[0]

    exts = [".jpg", ".jpeg", ".png", ".bmp"]

    for img_dir in image_dirs:
        for ext in exts:
            img_path = os.path.join(img_dir, base + ext)
            if os.path.exists(img_path):
                return img_path

    return None


def remove_invalid_label(label_path, image_path):
    # remove o label e sua imagem associada.
    print(f"Removendo label inválido: {label_path}")
    os.remove(label_path)

    if image_path:
        print(f"Removendo imagem correspondente: {image_path}")
        os.remove(image_path)


def scan_and_clean():
    valid_classes = load_valid_classes()
    removed = 0

    for label_dir in LABEL_DIRS:
        label_files = glob.glob(os.path.join(label_dir, "*.txt"))

        for label_path in label_files:
            remove_label = False

            with open(label_path, "r") as f:
                for line in f:
                    if not line.strip():
                        continue

                    parts = line.split()
                    cls = int(parts[0])

                    if cls not in valid_classes:
                        print(f"classe inválida detectada em {label_path}: {cls}")
                        remove_label = True
                        break

            if remove_label:
                image_path = find_image_for_label(label_path, IMAGE_DIRS)
                remove_invalid_label(label_path, image_path)
                removed += 1

    print(f"Total de labels removidos: {removed}")


if __name__ == "__main__":
    scan_and_clean()
