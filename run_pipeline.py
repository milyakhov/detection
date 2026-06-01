import os
import sys
import subprocess
import argparse
from pathlib import Path

def run_step(cmd, step_name):
    print(f"\n{'='*60}")
    print(f"▶  ЗАПУСК: {step_name}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(f" Ошибка в {step_name}:")
        print(result.stderr)
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Полный пайплайн анализа видео")
    parser.add_argument('--video', type=str, required=True, help='Путь к видеофайлу')
    parser.add_argument('--output', type=str, default='output', help='Папка для результатов')
    parser.add_argument('--interval', type=float, default=1.0, help='Интервал кадров (сек)')
    parser.add_argument('--skip', type=int, default=1, help='Пропуск кадров для OCR')
    args = parser.parse_args()

    video_path = Path(args.video).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Пути для каждого этапа
    paths = {
        'frames': output_dir / 'frames',
        'audio': output_dir / 'audio',
        'ocr': output_dir / 'ocr',
        'yolo': output_dir / 'yolo',
        'resnet': output_dir / 'resnet',
        'qwen': output_dir / 'qwen',
        'report': output_dir / 'report.json'
    }

    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)

    video_name = video_path.stem

    # 1. Нарезка видео
    run_step([
        sys.executable, 'pz2_video_to_frames.py',
        '--video', str(video_path),
        '--output', str(paths['frames']),
        '--interval', str(args.interval),
        '--name', video_name
    ], "PZ2: Нарезка кадров")

    # 2. Аудио
    run_step([
        sys.executable, 'pz4_audio_transcribe.py',
        '--video', str(video_path),
        '--output', str(paths['audio'])
    ], "PZ4: Распознавание аудио")

    # 3. OCR
    run_step([
        sys.executable, 'pz3_true.py',
        '--frames', str(paths['frames']),
        '--output', str(paths['ocr']),
        '--skip', str(args.skip)
    ], "PZ3: Распознавание текста")

    # 4. YOLO
    run_step([
        sys.executable, 'pz5_yolo_detection.py',
        '--frames', str(paths['frames']),
        '--output', str(paths['yolo']),
        '--model', 'yolo11n.pt'
    ], "PZ5: Детекция объектов")

    # 5. ResNet
    run_step([
        sys.executable, 'pz6_resnet_classification.py',
        '--frames', str(paths['frames']),
        '--output', str(paths['resnet'])
    ], "PZ6: Классификация сцен")

    # 6. Qwen (опционально, можно отключить если долго)
    # run_step([...], "PZ7: Описание кадров")

    # 7. Агрегация
    run_step([
        sys.executable, 'pz8_aggregator.py',
        '--video', str(video_path),
        '--output', str(paths['report']),
        '--frames-dir', str(paths['frames']),
        '--audio-dir', str(paths['audio']),
        '--ocr-dir', str(paths['ocr']),
        '--yolo-dir', str(paths['yolo']),
        '--resnet-dir', str(paths['resnet'])
    ], "PZ8: Сборка итогового отчёта")

    print(f"\n  ГОТОВО! Итоговый отчёт: {paths['report']}")

if __name__ == "__main__":
    main()