import os
import sys
import json
import cv2
import time
import argparse
from datetime import datetime
from pathlib import Path

# Добавляем корень проекта в путь для импорта конфига
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from config.detection_rules import get_violation_from_visual, get_violation_from_text, SUBCLASS_TO_CLASS_MAP
except ImportError:
    # Fallback правила, если конфиг не найден
    VISUAL_MAP = {
        "bottle": "alcohol", "wine glass": "alcohol", "wine bottle": "alcohol", 
        "cup": "alcohol", "goblet": "alcohol", "red wine": "alcohol", 
        "whiskey jug": "alcohol", "corkscrew": "alcohol",
        "cigarette": "smoking", "vape": "smoking", "tobacco shop": "smoking", 
        "lighter": "smoking", "hookah": "smoking", "pipe": "smoking", "matchstick": "smoking",
        "syringe": "drugs",
        "knife": "violence", "assault rifle": "violence", "revolver": "violence", 
        "rifle": "violence", "bow": "violence", "machine gun": "violence",
        "military uniform": "violence", "bulletproof vest": "violence", 
        "tank": "violence", "warplane": "violence", "missile": "violence", 
        "cannon": "violence", "projectile": "violence",
        "ski mask": "violence", "gasmask": "violence", "guillotine": "violence",
        "prison": "violence"
    }
    TEXT_MAP = {
        "алкоголь": "alcohol", "пиво": "alcohol", "водка": "alcohol", "вино": "alcohol", 
        "выпить": "alcohol", "бухать": "alcohol", "шампанское": "alcohol", "коньяк": "alcohol",
        "сигарет": "smoking", "курить": "smoking", "табак": "smoking", "закурил": "smoking",
        "вейп": "smoking", "электронн": "smoking",
        "наркот": "drugs", "кокс": "drugs", "таблетк": "drugs", "доза": "drugs", "героин": "drugs",
        "убить": "violence", "кровь": "violence", "стреля": "violence", "взрыв": "violence",
        "драка": "violence", "избить": "violence", "оружие": "violence", "автомат": "violence",
        "снаряд": "violence", "бомба": "violence", "пуля": "violence", "вальтер": "violence",
        "сука": "obscene_language", "бля": "obscene_language", "хуй": "obscene_language", 
        "пизд": "obscene_language", "ебан": "obscene_language", "мат": "obscene_language",
        "нацизм": "extremism", "нацист": "extremism", "нацисты": "extremism",
        "гитлер": "extremism", "фашизм": "extremism", "фашист": "extremism",
        "рейх": "extremism", "фюрер": "extremism", "вермахт": "extremism",
        "свастик": "extremism", "сс": "extremism", "гестапо": "extremism",
        "казино": "ludomania", "слоты": "ludomania", "ставки": "ludomania", 
        "бет": "ludomania", "выигрыш": "ludomania", "покер": "ludomania",
        "гей": "lgbt", "лесби": "lgbt", "голубой": "lgbt"
    }
    SUBCLASS_TO_CLASS_MAP = {
        "alcohol": "DRUGS", "smoking": "DRUGS", "drugs": "DRUGS", 
        "violence": "DEVIANT", "obscene_language": "DEVIANT", "vandalism": "DEVIANT",
        "extremism": "TERRORISM", "lgbt": "ANTITRADITIONAL", "ludomania": "LUDOMANIA"
    }
    def get_violation_from_visual(k):
        for vk, vs in VISUAL_MAP.items():
            if vk in k.lower(): return vs
        return None
    def get_violation_from_text(t):
        for tk, ts in TEXT_MAP.items():
            if tk in t.lower(): return ts
        return None

def format_time(seconds):
    """Форматирует секунды в HH:MM:SS"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def load_audio_detections(audio_dir, fps):
    """Загружает транскрипт Whisper и маппит на нарушения"""
    detections = []
    transcript_path = next(audio_dir.glob("*_transcript.json"), None)
    if not transcript_path:
        print(f"⚠️ Файл транскрипта не найден в {audio_dir}")
        return detections

    with open(transcript_path, "r", encoding="utf-8") as f:
        segments = json.load(f)

    for seg in segments:
        text = seg.get("text", "")
        subclass = get_violation_from_text(text)
        if subclass:
            start_sec = seg.get("start", 0)
            end_sec = seg.get("end", 0)
            detections.append({
                "start_sec": start_sec, "end_sec": end_sec,
                "start_frame": int(start_sec * fps), "end_frame": int(end_sec * fps),
                "subclass": subclass, "type": "AUDIO", "confidence": 0.98,
                "text": text.strip()[:50]  # Первые 50 символов для отладки
            })
    print(f"  Аудио: найдено {len(detections)} нарушений в транскрипте")
    return detections

def load_ocr_detections(ocr_dir, fps):
    """Загружает OCR текст с таймкодами и маппит на нарушения"""
    detections = []
    meta_path = ocr_dir / "metadata.json"
    if not meta_path.exists():
        print(f"⚠️ Файл metadata.json не найден в {ocr_dir}")
        return detections

    with open(meta_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    lines = data.get("lines", [])
    if not lines:
        print(f"⚠️ В OCR не найдено строк")
        return detections

    for item in lines:
        text = item.get("text", "")
        timestamp = item.get("timestamp_sec", 0.0)
        
        subclass = get_violation_from_text(text)
        if subclass:
            start_sec = timestamp
            end_sec = timestamp + 1.5  # Текст обычно висит 1.5 секунды
            
            detections.append({
                "start_sec": start_sec, "end_sec": end_sec,
                "start_frame": int(start_sec * fps), "end_frame": int(end_sec * fps),
                "subclass": subclass, "type": "VIDEO", "confidence": 0.92,
                "text": text.strip()
            })
    print(f"  OCR: найдено {len(detections)} нарушений в тексте на кадрах")
    return detections

def load_yolo_detections(yolo_dir, fps):
    """Загружает детекции YOLO и маппит на нарушения"""
    detections = []
    json_dir = yolo_dir / "json"
    if not json_dir.exists():
        print(f"⚠️ Папка json не найдена в {yolo_dir}")
        return detections

    json_files = sorted(json_dir.glob("*.json"))
    print(f"  YOLO: обрабатываю {len(json_files)} файлов...")
    
    for jf in json_files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                yolo_res = json.load(f)
            
            # Парсим время из имени файла: frame_000001_sec_000.47.json
            try:
                sec_str = jf.stem.split("_sec_")[1]
                sec = float(sec_str)
            except:
                continue
            
            boxes = yolo_res.get("boxes", [])
            for box in boxes:
                cls_name = box.get("name", box.get("class", "")).lower()
                conf = box.get("confidence", 0)
                if conf < 0.25: continue  # Порог для YOLO
                
                subclass = get_violation_from_visual(cls_name)
                if subclass:
                    detections.append({
                        "start_sec": sec, "end_sec": sec + (1/fps),
                        "start_frame": int(sec * fps), "end_frame": int(sec * fps) + 1,
                        "subclass": subclass, "type": "VIDEO", "confidence": round(conf, 3),
                        "object": cls_name
                    })
        except Exception as e:
            continue
    
    print(f"  YOLO: найдено {len(detections)} объектов-нарушений")
    return detections

def load_resnet_detections(resnet_dir, fps):
    """Загружает классификации ResNet и маппит на нарушения"""
    detections = []
    meta_path = resnet_dir / "classification_summary.json"
    if not meta_path.exists():
        print(f"⚠️ Файл classification_summary.json не найден в {resnet_dir}")
        return detections

    with open(meta_path, "r", encoding="utf-8") as f:
        classifications = json.load(f)

    print(f"  ResNet: обрабатываю {len(classifications)} кадров...")
    
    for fname, top_classes in classifications.items():
        try:
            # Парсим время из имени файла
            if "_sec_" not in fname: continue
            sec_str = fname.split("_sec_")[1].split(".")[0]
            sec = float(sec_str)
            
            if not top_classes: continue
            
            # Берем топ-3 класса (с вероятностью > 0.02)
            for cls_data in top_classes[:3]:
                # Убираем пробелы из ключей и значений
                cls_name = cls_data.get("class", "").strip().lower()
                prob = cls_data.get("probability", 0)
                
                if prob < 0.03: continue  # Сниженный порог для ResNet
                
                subclass = get_violation_from_visual(cls_name)
                if subclass:
                    detections.append({
                        "start_sec": sec, "end_sec": sec + (1/fps),
                        "start_frame": int(sec * fps), "end_frame": int(sec * fps) + 1,
                        "subclass": subclass, "type": "VIDEO", 
                        "confidence": round(prob, 3),
                        "scene": cls_name
                    })
        except Exception as e:
            continue
    
    print(f"  ResNet: найдено {len(detections)} сцен-нарушений")
    return detections

def group_detections(raw_dets, gap_threshold=2.0):
    """Объединяет соседние детекции одного класса в интервалы"""
    if not raw_dets: 
        return []
    
    # Сортируем по времени и типу
    raw_dets.sort(key=lambda x: (x["start_sec"], x["subclass"], x["type"]))
    
    grouped = []
    current = raw_dets[0].copy()
    
    for det in raw_dets[1:]:
        same_subclass = det["subclass"] == current["subclass"]
        same_type = det["type"] == current["type"]
        close_time = (det["start_sec"] - current["end_sec"]) <= gap_threshold
        
        if same_subclass and same_type and close_time:
            # Объединяем интервалы
            current["end_sec"] = max(current["end_sec"], det["end_sec"])
            current["end_frame"] = max(current["end_frame"], det["end_frame"])
            current["confidence"] = max(current["confidence"], det["confidence"])
        else:
            grouped.append(current)
            current = det.copy()
    
    grouped.append(current)
    return grouped

def main():
    start_time = time.time()
    parser = argparse.ArgumentParser(description="Агрегатор результатов (ПЗ 8)")
    parser.add_argument("--video", required=True, help="Путь к видео")
    parser.add_argument("--output", required=True, help="Путь для итогового JSON")
    parser.add_argument("--audio-dir", default=None, help="Папка с аудио")
    parser.add_argument("--ocr-dir", default=None, help="Папка с OCR")
    parser.add_argument("--yolo-dir", default=None, help="Папка с YOLO")
    parser.add_argument("--resnet-dir", default=None, help="Папка с ResNet")
    args = parser.parse_args()

    # Получаем метаданные видео
    video_path = Path(args.video)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps if fps > 0 else 0
    cap.release()

    print(f"\n{'='*60}")
    print(f"АГРЕГАТОР РЕЗУЛЬТАТОВ (ПЗ 8)")
    print(f"{'='*60}")
    print(f"Видео: {fps:.2f} FPS, {total_frames} кадров, {duration_sec:.1f} сек")
    print(f"{'='*60}\n")

    # Собираем все детекции
    all_raw = []
    
    if args.audio_dir:
        print("Загрузка аудио...")
        all_raw.extend(load_audio_detections(Path(args.audio_dir), fps))
    
    if args.ocr_dir:
        print("Загрузка OCR...")
        all_raw.extend(load_ocr_detections(Path(args.ocr_dir), fps))
    
    if args.yolo_dir:
        print("Загрузка YOLO...")
        all_raw.extend(load_yolo_detections(Path(args.yolo_dir), fps))
    
    if args.resnet_dir:
        print("Загрузка ResNet...")
        all_raw.extend(load_resnet_detections(Path(args.resnet_dir), fps))

    print(f"\n{'='*60}")
    print(f"Всего сырых срабатываний: {len(all_raw)}")
    print(f"{'='*60}\n")

    # Группируем по интервалам
    grouped = group_detections(all_raw, gap_threshold=2.0)
    print(f"Сгруппировано в интервалов: {len(grouped)}\n")

    # Формируем итоговый JSON
    detections_out = []
    for det in grouped:
        subclass = det["subclass"]
        main_class = SUBCLASS_TO_CLASS_MAP.get(subclass, "UNKNOWN")
        
        detections_out.append({
            "startFrame": int(det["start_frame"]),
            "endFrame": int(det["end_frame"]),
            "start_time": format_time(det["start_sec"]),
            "end_time": format_time(det["end_sec"]),
            "time_interval": f"{format_time(det['start_sec'])} - {format_time(det['end_sec'])}",
            "class": main_class,
            "subclass": subclass,
            "confidence": det["confidence"],
            "type": det["type"]
        })

    processing_time = time.time() - start_time
    
    # Формируем отчет
    report = {
        "report_type": "TIME_BASED_REPORT",
        "source_info": {
            "frameCount": total_frames,
            "fps": round(fps, 2),
            "video_duration_formatted": format_time(duration_sec),
            "analysis_timestamp": datetime.now().isoformat()
        },
        "detections": detections_out,
        "sourceInfo": {
            "frameCount": total_frames,
            "fps": round(fps, 2),
            "video_path": str(video_path),
            "video_duration_seconds": round(duration_sec, 2),
            "processing_time_seconds": round(processing_time, 2),
            "video_duration_formatted": format_time(duration_sec),
            "processing_time_formatted": format_time(processing_time),
            "analysis_timestamp": datetime.now().isoformat()
        }
    }

    # Сохраняем результат
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"{'='*60}")
    print(f"ОТЧЕТ СОХРАНЕН: {out_path}")
    print(f"{'='*60}")
    print(f"Время обработки: {format_time(processing_time)}")
    print(f"Всего нарушений: {len(detections_out)}")
    
    if detections_out:
        print(f"\nОбнаруженные нарушения:")
        for d in detections_out[:15]:  # Первые 15
            print(f"  [{d['time_interval']}] {d['class']}:{d['subclass']} ({d['type']}) conf={d['confidence']}")
        if len(detections_out) > 15:
            print(f"  ... и ещё {len(detections_out) - 15} нарушений")
    
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()