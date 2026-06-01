import os
import torch
import json
import argparse
import time
from pathlib import Path
from PIL import Image
from torchvision import models, transforms
import torch.nn.functional as F


def process_classification(frames_folder: str, output_folder: str, 
                          model_name: str = 'resnet50'):
    """
    Классификация сцен с помощью ResNet.
    """
    source_path = Path(frames_folder)
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Загрузка модели
    print("Загрузка модели ResNet-50...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   Устройство: {device}")
    
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    model = models.resnet50(weights=weights).to(device)
    model.eval()
    
    categories = weights.meta["categories"]
    
    # Препроцессинг
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Поиск файлов
    valid_extensions = ('.png', '.jpg', '.jpeg')
    files_to_process = sorted([f for f in os.listdir(source_path) 
                               if f.lower().endswith(valid_extensions)])
    
    print(f"Обработка: {len(files_to_process)} кадров")
    
    all_results_json = {}
    
    for i, frame_name in enumerate(files_to_process):
        img_path = source_path / frame_name
        
        try:
            # Чтение и подготовка
            input_image = Image.open(img_path).convert('RGB')
            input_batch = preprocess(input_image).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(input_batch)
            
            probabilities = F.softmax(output[0], dim=0)
            top5_prob, top5_catid = torch.topk(probabilities, 5)
            
            # Результаты для кадра
            current_frame_results = []
            txt_content = f"Top-5 для {frame_name}:\n"
            
            for j in range(top5_prob.size(0)):
                idx = top5_catid[j].item()
                label = categories[idx].lower()
                score = top5_prob[j].item()
                
                current_frame_results.append({
                    "class": label,
                    "probability": round(score, 4)
                })
                txt_content += f"- {label}: {score:.2%}\n"
            
            all_results_json[frame_name] = current_frame_results
            
            # Сохранение TXT
            txt_name = frame_name.rsplit('.', 1)[0] + ".txt"
            with open(output_path / txt_name, 'w', encoding='utf-8') as f:
                f.write(txt_content)
            
            if (i + 1) % 10 == 0:
                print(f"Готово: {i + 1}/{len(files_to_process)}")
                
        except Exception as e:
            print(f"Ошибка на кадре {frame_name}: {e}")
            continue
    
    # Сохранение общего JSON
    with open(output_path / "classification_summary.json", 'w', encoding='utf-8') as f:
        json.dump(all_results_json, f, ensure_ascii=False, indent=2)
    
    print(f"\n  Обработка завершена!")
    print(f"   Результаты: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Классификация сцен ResNet - ПЗ 6")
    parser.add_argument('--frames', type=str, required=True, help='Папка с кадрами')
    parser.add_argument('--output', type=str, required=True, help='Папка для результатов')
    parser.add_argument('--model', type=str, default='resnet50',
                       choices=['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152'],
                       help='Модель ResNet')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.frames):
        print(f"Ошибка: папка с кадрами не найдена: {args.frames}")
        return
    
    try:
        process_classification(
            frames_folder=args.frames,
            output_folder=args.output,
            model_name=args.model
        )
    except Exception as e:
        print(f"Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()