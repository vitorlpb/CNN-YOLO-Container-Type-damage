from ultralytics import YOLO
import os

if __name__ == "__main__":
    model_path = r"runs_train\det_container_v11_final2\weights\best.pt"
    val_dir = r"archive\images\val"
    google_images_dir = r"google_images"
    
    model = YOLO(model_path)
    dataYaml = "archive/data.yaml"
    model.val(data=dataYaml, imgsz=1024)
    model.predict(google_images_dir, save=True)

    

