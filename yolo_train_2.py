from ultralytics import YOLO
import os

DATASET_YAML = "archive/data.yaml" 
RESIZE = 1024                   
EPOCHS_STAGE1 = 25              
EPOCHS_STAGE2 = 100             
BATCH = 8                       
DEVICE = 0                      
MODEL = "yolo11m.pt"            
PROJECT = "runs_train"          
NAME = "det_container_v11"      

import glob
import os

def find_stage1_best(project, name):
    pattern = os.path.join(project, f"det_container_v11_stage13", "weights", "best.pt")
    files = glob.glob(pattern)

    files.sort(key=os.path.getmtime, reverse=True)
    return files[0]


def train_stage1():
    model = YOLO(MODEL)

    model.train(
        data=DATASET_YAML,
        epochs=EPOCHS_STAGE1,
        imgsz=RESIZE,
        batch=BATCH,
        device=DEVICE,
        workers=4,

        freeze=10,          
        lr0=0.0015,         
        optimizer="AdamW",
        augment=True,       
        project=PROJECT,
        name=NAME + "_stage1",
        pretrained=True,
    )


def train_stage2():
    
    model2 = YOLO(best_stage1)

    results = model2.train(
        data=DATASET_YAML,
        epochs=EPOCHS_STAGE2,
        imgsz=RESIZE,
        batch=BATCH,
        device=DEVICE,
        workers=4,

        freeze=0,
        lr0=0.002,
        optimizer="AdamW",

        augment=True,

        patience=30,
        project=PROJECT,
        name=NAME + "_final",
        pretrained=True,
    )

    return results

if __name__ == "__main__":
    best_stage1 = find_stage1_best(PROJECT, NAME)
    results = train_stage2()

