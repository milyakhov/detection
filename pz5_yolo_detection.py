import os
import cv2
import json
import argparse
from pathlib import Path
from ultralytics import YOLO


def process_yolo_detection(frames_folder: str, output_folder: str, 
                          model_name: str = 'yolo11x.pt', confidence: float = 0.15):
    """
    Детекция объектов на кадрах с помощью YOLO.
    """
    source_path = Path(frames_folder)
    output_path = Path(output_folder)
    
    # Создание папок
    json_dir = output_path / "json"
    visual_dir = output_path / "visuals"
    for d in [json_dir, visual_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    # Инициализация модели
    print(f"Загрузка модели YOLO ({model_name})...")
    model = YOLO(model_name)
    
    # Список файлов
    valid_extensions = ('.png', '.jpg', '.jpeg', '.JPG', '.JPEG')
    files_to_process = sorted([f for f in os.listdir(source_path) 
                               if f.lower().endswith(valid_extensions)])
    
    print(f"Всего кадров для обработки: {len(files_to_process)}")
    
    for i, frame_name in enumerate(files_to_process):
        full_frame_path = source_path / frame_name
        
        try:
            # Детекция с трекером
            results = model.track(
                source=str(full_frame_path),
                conf=confidence,
                iou=0.45,
                imgsz=1280,
                augment=True,
                agnostic_nms=True,
                persist=True,
                tracker="bytetrack.yaml",
                save=False,
                verbose=False
            )
            
            res = results[0]
            
            # Сохранение визуализации
            annotated_img = res.plot(line_width=2, font_size=1)
            cv2.imwrite(str(visual_dir / frame_name), annotated_img)
            
            # Сохранение JSON
            json_file_name = frame_name.rsplit('.', 1)[0] + ".json"
            with open(json_dir / json_file_name, 'w', encoding='utf-8') as f:
                f.write(res.to_json())
            
            if (i + 1) % 10 == 0:
                print(f"Обработано кадров: {i + 1}/{len(files_to_process)}")
                
        except Exception as e:
            print(f"Ошибка на кадре {frame_name}: {e}")
            continue
    
    print(f"\n  Обработка завершена!")
    print(f"   JSON: {json_dir}")
    print(f"   Визуализация: {visual_dir}")


def main():
    parser = argparse.ArgumentParser(description="Детекция объектов YOLO - ПЗ 5")
    parser.add_argument('--frames', type=str, required=True, help='Папка с кадрами')
    parser.add_argument('--output', type=str, required=True, help='Папка для результатов')
    parser.add_argument('--model', type=str, default='yolo11x.pt',
                       choices=['yolo11n.pt', 'yolo11s.pt', 'yolo11m.pt', 'yolo11l.pt', 'yolo11x.pt',
                               'yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt'],
                       help='Модель YOLO')
    parser.add_argument('--conf', type=float, default=0.15, 
                       help='Порог уверенности (0.0-1.0)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.frames):
        print(f"Ошибка: папка с кадрами не найдена: {args.frames}")
        return
    
    try:
        process_yolo_detection(
            frames_folder=args.frames,
            output_folder=args.output,
            model_name=args.model,
            confidence=args.conf
        )
    except Exception as e:
        print(f"Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()