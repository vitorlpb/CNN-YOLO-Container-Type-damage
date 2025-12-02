import os
import cv2
import yaml
import glob
import shutil

DATASET_DIR = "archive"
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LABELS_DIR = os.path.join(DATASET_DIR, "labels")
DATA_YAML = os.path.join(DATASET_DIR, "data.yaml")

BAD_DIR = "bad_samples"
os.makedirs(BAD_DIR, exist_ok=True)


MIN_AREA = 0.0002          # muito pequeno
MAX_AREA = 0.20            # suspeito
HARD_REMOVE_AREA = 0.50    # >50% da imagem → remover

def load_classes():
    with open(DATA_YAML, "r") as f:
        data = yaml.safe_load(f)
    return data["names"], data["nc"]

def fix_range(v):
    return max(0, min(1, v))

def move_pair(txt_path, img_path):
    # move label + imagem para BAD_DIR
    if os.path.exists(txt_path):
        shutil.move(txt_path, os.path.join(BAD_DIR, os.path.basename(txt_path)))
    if os.path.exists(img_path):
        shutil.move(img_path, os.path.join(BAD_DIR, os.path.basename(img_path)))

def check_and_fix_label(txt_path, img_path, img_shape, nc):
    #s etecta OUTLIERS e corrige caixas válidas.
    problems = []
    outlier_detected = False
    extreme_outlier = False

    with open(txt_path, "r") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]

    corrected = []
    seen = set()
    h_img, w_img = img_shape[:2]

    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            problems.append("FORMATO INVALIDO")
            extreme_outlier = True
            continue

        cls, cx, cy, w, h = parts
        try:
            cls = int(cls)
            cx, cy, w, h = map(float, (cx, cy, w, h))
        except:
            problems.append("VALORES NAO NUMERICOS")
            extreme_outlier = True
            continue

        # classe inválida
        if cls < 0 or cls >= nc:
            problems.append("CLASSE INVALIDA")
            extreme_outlier = True

        # corrigir coordenadas
        original = (cx, cy, w, h)
        cx, cy, w, h = map(fix_range, (cx, cy, w, h))
        if original != (cx, cy, w, h):
            problems.append("COORDENADAS AJUSTADAS")
            outlier_detected = True

        area = w * h

        # outlier pequeno
        if area < MIN_AREA:
            problems.append(f"BBOX MUITO PEQUENA {area:.6f}")
            outlier_detected = True

        # outlier grande
        if area > MAX_AREA:
            problems.append(f"BBOX MUITO GRANDE {area:.3f}")
            outlier_detected = True

        # EXTREMO — remover tudo
        if area > HARD_REMOVE_AREA:
            problems.append(f"AREA EXTREMA {area:.3f}")
            extreme_outlier = True
            continue

        # duplicata
        key = (cls, cx, cy, w, h)
        if key in seen:
            problems.append("DUPLICATA REMOVIDA")
            outlier_detected = True
            continue

        seen.add(key)
        corrected.append(f"{cls} {cx} {cy} {w} {h}\n")

    # SE é extremo → mover imagem e label
    if extreme_outlier or len(corrected) == 0:
        move_pair(txt_path, img_path)
        return problems, True

    # salvar correções
    with open(txt_path, "w") as f:
        f.writelines(corrected)

    return problems, outlier_detected

def process_split(split, outlier_list):
    img_dir = os.path.join(IMAGES_DIR, split)
    lbl_dir = os.path.join(LABELS_DIR, split)

    label_files = glob.glob(lbl_dir + "/*.txt")

    for lbl_path in label_files:
        base = os.path.splitext(os.path.basename(lbl_path))[0]

        # localizar imagem
        img_path = None
        for ext in [".jpg", ".png", ".jpeg"]:
            candidate = os.path.join(img_dir, base + ext)
            if os.path.exists(candidate):
                img_path = candidate
                break

        if img_path is None:
            outlier_list.append([lbl_path, "LABEL SEM IMAGEM"])
            shutil.move(lbl_path, os.path.join(BAD_DIR, os.path.basename(lbl_path)))
            continue

        img = cv2.imread(img_path)
        if img is None:
            outlier_list.append([lbl_path, "IMAGEM CORROMPIDA"])
            move_pair(lbl_path, img_path)
            continue

        problems, is_outlier = check_and_fix_label(lbl_path, img_path, img.shape, NC)

        if is_outlier:
            outlier_list.append([lbl_path, "; ".join(problems)])

def main():
    global NAMES, NC
    NAMES, NC = load_classes()

    outliers = []

    for split in ["train", "val", "test"]:
        process_split(split, outliers)

    with open("outliers.csv", "w", encoding="utf-8") as f:
        f.write("arquivo,problema\n")
        for row in outliers:
            f.write(f"{row[0]},{row[1]}\n")

    print("Outliers listados em outliers.csv")
    print(f"Amostras ruins movidas para: {BAD_DIR}/")

if __name__ == "__main__":
    main()
