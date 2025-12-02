import os
import cv2
import numpy as np
import glob
from tqdm import tqdm

IMG_DIR = 'archive/images/train'
LABEL_DIR = 'archive/labels/train'
CLASSES = ['DEFRAME', 'DENT', 'RUST', 'HOLE'] 

def check_dataset():
    print(f"Verificando integridade dos dados em: {IMG_DIR}")
    
    img_files = glob.glob(os.path.join(IMG_DIR, '*.jpg')) + glob.glob(os.path.join(IMG_DIR, '*.png'))
    

    corrupted = 0
    missing_labels = 0
    total_boxes = 0

    os.makedirs('debug_visuals', exist_ok=True)

    print(f"Encontradas {len(img_files)} imagens. Iniciando scan...")

    for i, img_path in enumerate(tqdm(img_files)):
        # tenta abrir a imagem (Check de Corrupção)
        img = cv2.imread(img_path)
        if img is None:
            print(f" Imagem CORROMPIDA: {img_path}")
            corrupted += 1
            continue

        h, w, _ = img.shape
        
        # busca o label correspondente
        basename = os.path.basename(img_path)
        label_name = os.path.splitext(basename)[0] + '.txt'
        label_path = os.path.join(LABEL_DIR, label_name)

        if not os.path.exists(label_path):
            missing_labels += 1
            continue

        # le e valida coordenadas
        with open(label_path, 'r') as f:
            lines = f.readlines()

        has_error = False
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            
            # Checa se normalização está correta (0 a 1)
            if cx > 1 or cy > 1 or bw > 1 or bh > 1:
                print(f" Erro de Coordenada (>1) em {label_name}: {line.strip()}")
                has_error = True
            
            if cx < 0 or cy < 0:
                print(f" Erro de Coordenada Negativa em {label_name}")
                has_error = True

            total_boxes += 1

            # desenha box para as primeiras 20 imagens apenas
            if i < 20:
                # Desnormaliza para pixels
                x1 = int((cx - bw / 2) * w)
                y1 = int((cy - bh / 2) * h)
                x2 = int((cx + bw / 2) * w)
                y2 = int((cy + bh / 2) * h)

                color = (0, 255, 0) # Verde
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, CLASSES[cls_id] if cls_id < len(CLASSES) else str(cls_id), 
                           (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        if i < 20:
            cv2.imwrite(f'debug_visuals/debug_{basename}', img)

    print(f"Imagens Corrompidas: {corrupted}")
    print(f"Labels Faltantes: {missing_labels}")
    print(f"Total de Caixas (Boxes) lidas: {total_boxes}")

if __name__ == "__main__":
    check_dataset()