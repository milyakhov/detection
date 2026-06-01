import os
import json
import argparse
from pathlib import Path
from faster_whisper import WhisperModel
from moviepy.editor import VideoFileClip


def extract_audio(video_path: str, output_audio_path: str) -> bool:
    """
    Извлекает аудио из видеофайла.
    """
    print(f"1. Извлечение аудио из {video_path}...")
    
    try:
        clip = VideoFileClip(video_path)
        clip.audio.write_audiofile(output_audio_path, verbose=False, logger=None)
        clip.close()
        print(f"   Аудио сохранено: {output_audio_path}")
        return True
    except Exception as e:
        print(f"   Ошибка при извлечении аудио: {e}")
        return False


def transcribe_audio(audio_path: str, model_size: str = 'turbo', language: str = 'ru') -> list:
    """
    Распознавание речи с помощью faster-whisper.
    """
    print(f"\n2. Загрузка модели faster-whisper ({model_size})...")
    
    # Определяем устройство
    device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    
    model = WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        download_root=os.path.join(os.path.expanduser("~"), ".cache", "faster-whisper")
    )
    
    print(f'3. Распознавание речи на {device} (может занять время)...')
    
    # Генератор сегментов
    segments, info = model.transcribe(
        audio_path,
        language=language,
        beam_size=5,
        vad_filter=True,  # Удаляет тишину
        vad_parameters=dict(min_silence_duration_ms=500)
    )
    
    # Формируем список результатов
    rows = []
    for segment in segments:
        rows.append({
            'start': round(segment.start, 2),
            'end': round(segment.end, 2),
            'text': segment.text.strip()
        })
    
    print(f"   Язык обнаружен: {info.language} (вероятность: {info.language_probability:.2f})")
    
    return rows


def main():
    parser = argparse.ArgumentParser(description="Распознавание аудио (faster-whisper) - ПЗ 4")
    parser.add_argument('--video', type=str, required=True, help='Путь к видеофайлу')
    parser.add_argument('--output', type=str, required=True, help='Папка для результатов')
    parser.add_argument('--model', type=str, default='turbo', 
                       choices=['tiny', 'base', 'small', 'medium', 'large-v3', 'turbo'],
                       help='Размер модели Whisper')
    parser.add_argument('--lang', type=str, default='ru', help='Язык распознавания')
    
    args = parser.parse_args()
    
    # Проверка файла
    if not os.path.exists(args.video):
        print(f"Ошибка: видеофайл не найден: {args.video}")
        return
    
    # Создание папки вывода
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Пути для аудио и JSON
    video_name = Path(args.video).stem
    audio_path = output_path / f"{video_name}.wav"
    json_path = output_path / f"{video_name}_transcript.json"
    
    try:
        # Шаг 1: Извлечение аудио
        if not extract_audio(args.video, str(audio_path)):
            return
        
        # Шаг 2: Распознавание
        transcript = transcribe_audio(str(audio_path), args.model, args.lang)
        
        # Шаг 3: Сохранение JSON
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(transcript, f, ensure_ascii=False, indent=4)
        
        print(f'\n Обработка завершена!')
        print(f'   Аудио: {audio_path}')
        print(f'   JSON: {json_path}')
        
        # Вывод первых строк
        print("\nПервые строки транскрипта:")
        for row in transcript[:5]:
            print(f"  [{row['start']:.2f} - {row['end']:.2f}]: {row['text']}")
        
    except Exception as e:
        print(f"\n Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()