import os
import json
import argparse
import textwrap
import torch
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


def draw_text_on_image(img_path: str, text: str, save_path: str):
    """
    Добавляет текст на изображение.
    """
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    
    # Загрузка шрифта
    try:
        font = ImageFont.truetype("roboto.ttf", size=max(16, int(h * 0.03)))
    except:
        font = ImageFont.load_default()
    
    # Расчет переноса строк
    char_width = font.getbbox("а")[2] if font.getbbox("а") else 10
    chars_per_line = max(40, int(w / char_width))
    lines = textwrap.wrap(text, width=chars_per_line)
    
    # Создание холста
    line_height = font.getbbox("А")[3] + 5 if font.getbbox("А") else 20
    bar_height = len(lines) * line_height + 20
    
    new_img = Image.new("RGB", (w, h + bar_height), "black")
    new_img.paste(img, (0, 0))
    
    # Рисование текста
    draw = ImageDraw.Draw(new_img)
    y_text = h + 10
    for line in lines:
        draw.text((10, y_text), line, font=font, fill="white")
        y_text += line_height
    
    new_img.save(save_path)


def process_qwen_description(frames_folder: str, output_folder: str,
                            model_name: str = 'Qwen/Qwen2-VL-2B-Instruct',
                            prompt: str = "Кратко опиши, что происходит на этом кадре, какие объекты видны."):
    """
    Генерация описаний кадров с помощью Qwen2-VL.
    """
    source_path = Path(frames_folder)
    output_path = Path(output_folder)
    visual_dir = output_path / "visuals"
    output_path.mkdir(parents=True, exist_ok=True)
    visual_dir.mkdir(parents=True, exist_ok=True)
    
    # Загрузка модели
    print(f"Загрузка модели {model_name} (может занять время)...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   Устройство: {device}")
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None
    )
    
    if device == "cpu":
        model = model.to(device)
    
    processor = AutoProcessor.from_pretrained(model_name)
    
    # Поиск файлов
    valid_extensions = ('.png', '.jpg', '.jpeg')
    files_to_process = sorted([f for f in os.listdir(source_path) 
                               if f.lower().endswith(valid_extensions)])
    
    if not files_to_process:
        print(f"Кадры не найдены в папке {source_path}")
        return
    
    print(f"Генерация описаний: {len(files_to_process)} кадров")
    all_results_json = {}
    
    for i, frame_name in enumerate(files_to_process):
        img_path = str(source_path / frame_name)
        visual_save_path = str(visual_dir / frame_name)
        
        try:
            # Формирование запроса
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img_path},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            
            # Подготовка данных
            text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            
            inputs = processor(
                text=[text_prompt],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(device)
            
            # Генерация
            generated_ids = model.generate(**inputs, max_new_tokens=100)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0].strip()
            
            # Сохранение
            all_results_json[frame_name] = output_text.lower()
            
            # Создание картинки с подписью
            draw_text_on_image(img_path, output_text.lower(), visual_save_path)
            
            if (i + 1) % 10 == 0:
                print(f"Обработано: {i + 1}/{len(files_to_process)}")
                
        except Exception as e:
            print(f"Ошибка на кадре {frame_name}: {e}")
            continue
    
    # Сохранение JSON
    json_path = output_path / "descriptions.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_results_json, f, ensure_ascii=False, indent=2)
    
    print(f"\n  Обработка завершена!")
    print(f"   Результаты: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Описание кадров Qwen VL - ПЗ 7")
    parser.add_argument('--frames', type=str, required=True, help='Папка с кадрами')
    parser.add_argument('--output', type=str, required=True, help='Папка для результатов')
    parser.add_argument('--model', type=str, default='Qwen/Qwen2-VL-2B-Instruct',
                       choices=['Qwen/Qwen2-VL-2B-Instruct', 'Qwen/Qwen2-VL-7B-Instruct'],
                       help='Модель Qwen VL')
    parser.add_argument('--prompt', type=str, 
                       default="Кратко опиши, что происходит на этом кадре, какие объекты видны.",
                       help='Промпт для модели')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.frames):
        print(f"Ошибка: папка с кадрами не найдена: {args.frames}")
        return
    
    try:
        process_qwen_description(
            frames_folder=args.frames,
            output_folder=args.output,
            model_name=args.model,
            prompt=args.prompt
        )
    except Exception as e:
        print(f"Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()