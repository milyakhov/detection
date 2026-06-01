import cv2
import os
import json
import re
from pathlib import Path
import easyocr
from rapidfuzz import fuzz
import argparse
import torch

def clean_text(text):
    if not text: return ""
    cleaned = re.sub(r'[^\w\s\-–—\'\".,;:!?]', '', text)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned

def is_new_line(new_line, history, threshold=85):
    if not new_line or len(new_line) < 2:
        return False
    recent_history = history[-30:] if len(history) > 30 else history
    for prev_line in recent_history:
        if fuzz.partial_ratio(new_line, prev_line) > threshold:
            return False
        if len(new_line) < 10 and fuzz.ratio(new_line, prev_line) > threshold:
            return False
    return True

def extract_timestamp_from_filename(filename):
    try:
        # Формат от ПЗ 2: frame_000000_sec_000.00.jpg
        sec_str = filename.split("_sec_")[1].split(".")[0]
        return float(sec_str)
    except (IndexError, ValueError):
        return 0.0

def process_frames_dataset(
    frames_folder, output_folder, ocr_lang='ru',
    frame_skip=1, confidence_threshold=0.4, dedup_threshold=85
):
    frames_path = Path(frames_folder)
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    frame_files = sorted([f for ext in image_extensions for f in frames_path.glob(ext)])

    if not frame_files:
        raise ValueError(f"Не найдено изображений в {frames_folder}")

    print(f"Найдено кадров: {len(frame_files)}")
    use_gpu = torch.cuda.is_available()
    print(f"Доступен GPU: {use_gpu}")
    print(f"Инициализация EasyOCR (язык: {ocr_lang})...")

    reader = easyocr.Reader([ocr_lang] if isinstance(ocr_lang, str) else ocr_lang, gpu=use_gpu, verbose=False)

    unique_detections = []
    text_history = []  # Храним только текст для дедупликации
    stats = {'processed': 0, 'detected': 0, 'duplicates_skipped': 0}

    print("Обработка началась...")

    for idx, frame_file in enumerate(frame_files):
        if idx % frame_skip != 0:
            continue

        stats['processed'] += 1
        img = cv2.imread(str(frame_file))
        if img is None: continue

        timestamp_sec = extract_timestamp_from_filename(frame_file.name)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        try:
            results = reader.readtext(gray, detail=1, paragraph=False)
            if not results: continue
            stats['detected'] += 1

            for (bbox, text, conf) in results:
                if conf < confidence_threshold: continue
                cleaned = clean_text(text)
                if len(cleaned) < 2: continue

                # Дедупликация по тексту
                if is_new_line(cleaned, text_history, dedup_threshold):
                    text_history.append(cleaned)
                    unique_detections.append({
                        "frame_name": frame_file.name,
                        "timestamp_sec": round(timestamp_sec, 2),
                        "text": cleaned,
                        "confidence": round(conf, 3)
                    })
                else:
                    stats['duplicates_skipped'] += 1
        except Exception as e:
            print(f"Ошибка в {frame_file.name}: {e}")
            continue

    # Сохранение результатов
    txt_file = output_path / 'credits.txt'
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join([d["text"] for d in unique_detections]))

    json_file = output_path / 'metadata.json'
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump({
            'total_lines': len(unique_detections),
            'stats': stats,
            'lines': unique_detections
        }, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("ГОТОВО")
    print("=" * 60)
    print(f"Обработано кадров: {stats['processed']}")
    print(f"Кадров с текстом: {stats['detected']}")
    print(f"Пропущено дубликатов строк: {stats['duplicates_skipped']}")
    print(f"Уникальных строк титров: {len(unique_detections)}")
    print(f"Результат: {txt_file}")
    print("=" * 60)

    return unique_detections

def main():
    parser = argparse.ArgumentParser(description="Извлечение бегущих титров (ПЗ 3)")
    parser.add_argument('--frames', type=str, required=True, help='Папка с кадрами')
    parser.add_argument('--output', type=str, required=True, help='Папка для результатов')
    parser.add_argument('--lang', type=str, default='ru', help='Язык (ru/en)')
    parser.add_argument('--skip', type=int, default=1, help='Пропуск кадров')
    parser.add_argument('--conf', type=float, default=0.4, help='Порог уверенности')
    parser.add_argument('--dedup', type=int, default=85, help='Порог дедупликации')
    args = parser.parse_args()

    if not os.path.exists(args.frames):
        print(f"Ошибка: папка {args.frames} не найдена")
        return

    try:
        process_frames_dataset(
            frames_folder=args.frames, output_folder=args.output,
            ocr_lang=args.lang, frame_skip=args.skip,
            confidence_threshold=args.conf, dedup_threshold=args.dedup
        )
    except Exception as e:
        print(f"Критическая ошибка: {e}")
        import traceback; traceback.print_exc()

if __name__ == "__main__":
    main()