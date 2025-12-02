import os
import cv2
import yaml
import glob
import csv
import json
import numpy as np

DATASET_DIR = "archive"
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LABELS_DIR = os.path.join(DATASET_DIR, "labels")
DATA_YAML = os.path.join(DATASET_DIR, "data.yaml")

MIN_AREA = 0.0001
MAX_AREA = 0.7     # bbox ocupando mais de 70% da imagem

REPORT_FILE = "report.csv"
STATS_FILE = "stats.json"


def load_classes():
    with open(DATA_YAML, "r") as f:
        data = yaml.safe_load(f)
    return data["names"], data["nc"]


def read_label_file(path):
    with open(path, "r") as f:
        return [l.strip() for l in f.readlines() if l.strip()]


def check_annotation_format(parts):
    # verifica se tem exatamente 5 colunas
    return len(parts) == 5


def fix_range(v):
    return max(0, min(1, v))


def process_label(txt_path, img_shape, nc):
    # valida e corrige um arquivo de label YOLO
    problems = []
    corrected_lines = []
    seen_boxes = set()

    h_img, w_img = img_shape[:2]

    lines = read_label_file(txt_path)

    if len(lines) == 0:
        problems.append("ARQUIVO DE LABEL VAZIO")

    for line in lines:
        parts = line.split()

        if not check_annotation_format(parts):
            problems.append(f"FORMATO INVÁLIDO: '{line}'")
            continue

        cls, cx, cy, w, h = parts
        try:
            cls = int(cls)
            cx, cy, w, h = map(float, (cx, cy, w, h))
        except:
            problems.append(f"VALORES NÃO NUMÉRICOS: '{line}'")
            continue

        # Classe inexistente
        if cls < 0 or cls >= nc:
            problems.append(f"CLASSE INEXISTENTE: {cls}")

        # Coordenadas corrigidas para [0,1]
        orig = (cx, cy, w, h)
        cx, cy, w, h = map(fix_range, (cx, cy, w, h))
        if orig != (cx, cy, w, h):
            problems.append("COORDENADAS AJUSTADAS PARA O RANGE [0,1]")

        # Área muito pequena
        area = w * h
        if area < MIN_AREA:
            problems.append(f"BBOX MUITO PEQUENA: área {area:.6f}")

        # Outlier muito grande
        if area > MAX_AREA:
            problems.append(f"BBOX MUITO GRANDE: área {area:.3f}")

        # Duplicata
        box_key = (cls, cx, cy, w, h)
        if box_key in seen_boxes:
            problems.append("DUPLICATA DETECTADA")
        seen_boxes.add(box_key)

        corrected_lines.append(f"{cls} {cx} {cy} {w} {h}\n")

    # Salvar arquivo corrigido
    with open(txt_path, "w") as f:
        f.writelines(corrected_lines)

    return problems, corrected_lines


def verify_split(split, report, stats):
    images_path = os.path.join(IMAGES_DIR, split)
    labels_path = os.path.join(LABELS_DIR, split)

    image_files = sorted(glob.glob(images_path + "/*"))
    label_files = sorted(glob.glob(labels_path + "/*.txt"))

    # indexação
    images_set = {os.path.splitext(os.path.basename(p))[0] for p in image_files}
    labels_set = {os.path.splitext(os.path.basename(p))[0] for p in label_files}

    # imagem sem label
    for img_base in images_set - labels_set:
        report.append([f"{split}/{img_base}", "IMAGEM SEM LABEL"])

    # label sem imagem
    for lbl_base in labels_set - images_set:
        report.append([f"{split}/{lbl_base}", "LABEL SEM IMAGEM"])

    # processar pares válidos
    for base in images_set & labels_set:
        img_path = os.path.join(images_path, base + ".jpg")
        if not os.path.exists(img_path):
            img_path = os.path.join(images_path, base + ".png")

        txt_path = os.path.join(labels_path, base + ".txt")

        img = cv2.imread(img_path)
        if img is None:
            report.append([txt_path, "IMAGEM CORROMPIDA"])
            continue

        problems, corrected = process_label(txt_path, img.shape, stats["nc"])
        if problems:
            report.append([txt_path, "; ".join(problems)])
        else:
            report.append([txt_path, "OK"])

        # estatísticas
        for line in corrected:
            cls, cx, cy, w, h = map(float, line.split())
            stats["class_counts"][int(cls)] += 1
            stats["bbox_areas"].append(w * h)


def main():
    names, nc = load_classes()

    report = []
    stats = {
        "nc": nc,
        "names": names,
        "class_counts": {i: 0 for i in range(nc)},
        "bbox_areas": []
    }

    for split in ["train", "val", "test"]:
        verify_split(split, report, stats)

    # gerar CSV final
    with open(REPORT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["arquivo", "problemas"])
        writer.writerows(report)

    # estatísticas JSON
    stats["bbox_mean_area"] = float(np.mean(stats["bbox_areas"])) if stats["bbox_areas"] else 0
    stats["bbox_median_area"] = float(np.median(stats["bbox_areas"])) if stats["bbox_areas"] else 0

    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, indent=4)

    print(f"Relatório salvo em: {REPORT_FILE}")
    print(f"Estatísticas salvas em: {STATS_FILE}")


if __name__ == "__main__":
    main()
