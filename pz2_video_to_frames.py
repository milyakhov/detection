import os
import cv2
import shutil
import argparse
from datetime import datetime
import yt_dlp


def download_video(url: str, output_path: str = "temp_video.mp4") -> bool:
    """
    Скачивает видео по URL.
    
    Args:
        url: Ссылка на видео (YouTube, RuTube, VK и др.)
        output_path: Путь для сохранения
    
    Returns:
        True если успешно, False иначе
    """
    print(f"Начинается скачивание видео: {url}")
    
    ydl_opts = {
        'format': 'best[ext=mp4]/best',
        'outtmpl': output_path,
        'quiet': False,
        'nocheckcertificate': True,
        'progress_hooks': [lambda d: print(f"Загрузка: {d.get('_percent_str', 'N/A')}", end='\r')],
    }
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        print("\nСкачивание завершено!")
        return True
    except Exception as e:
        print(f"\nОшибка при скачивании: {e}")
        return False


def create_dataset_folder(base_path: str = "dataset_frames", video_name: str = None) -> str:
    """
    Создает папку для датасета кадров.
    
    Args:
        base_path: Базовая папка для всех датасетов
        video_name: Имя видео (если None, используется timestamp)
    
    Returns:
        Путь к созданной папке
    """
    if video_name is None:
        video_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Очищаем имя от запрещенных символов
    video_name = video_name.replace('/', '_').replace('\\', '_').replace(':', '-')
    
    dataset_path = os.path.join(base_path, video_name)
    
    # Если папка существует, удаляем её
    if os.path.exists(dataset_path):
        shutil.rmtree(dataset_path)
    
    os.makedirs(dataset_path, exist_ok=True)
    print(f"Создана папка для кадров: {dataset_path}")
    
    return dataset_path


def process_video_to_dataset(
    video_path: str,
    output_folder: str,
    time_interval_sec: float = 1.0,
    save_format: str = "jpg",
    verbose: bool = True
):
    """
    Нарезает видео на кадры по временному интервалу.
    Фильтрация размытия отключена.
    
    Args:
        video_path: Путь к видеофайлу
        output_folder: Папка для сохранения кадров
        time_interval_sec: Интервал между кадрами (секунды)
        save_format: Формат сохранения ('jpg' или 'png')
        verbose: Выводить подробную статистику
    
    Returns:
        dict со статистикой обработки
    """
    # Проверка существования файла
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Видеофайл не найден: {video_path}")
    
    # Открываем видео
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Не удалось открыть видео: {video_path}")
    
    # Получаем параметры видео
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps if fps > 0 else 0
    
    if fps == 0:
        raise ValueError("Не удалось определить FPS видео")
    
    # Вычисляем шаг кадров
    frame_step = max(1, int(fps * time_interval_sec))
    
    if verbose:
        print("=" * 60)
        print("ИНФОРМАЦИЯ О ВИДЕО")
        print("=" * 60)
        print(f"Путь: {video_path}")
        print(f"Разрешение: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        print(f"FPS: {fps:.2f}")
        print(f"Длительность: {duration_sec:.1f} сек ({total_frames} кадров)")
        print(f"Интервал извлечения: {time_interval_sec} сек (каждый {frame_step}-й кадр)")
        print(f"Фильтрация размытия: ОТКЛЮЧЕНА")
        print(f"Формат сохранения: {save_format.upper()}")
        print("=" * 60)
        print("Обработка началась...")
    
    # Счетчики
    frame_count = 0
    saved_count = 0
    
    # Основной цикл обработки
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Проверяем шаг по времени
        if frame_count % frame_step == 0:
            # Вычисляем временную метку
            current_sec = frame_count / fps
            
            # Формируем имя файла с таймкодом (критично для агрегатора)
            frame_name = f"frame_{saved_count:06d}_sec_{current_sec:06.2f}.{save_format}"
            frame_path = os.path.join(output_folder, frame_name)
            
            # Сохраняем кадр
            if save_format.lower() == 'jpg':
                cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                cv2.imwrite(frame_path, frame)
            
            saved_count += 1
            
            # Прогресс
            if verbose and saved_count % 10 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"Сохранено кадров: {saved_count} | Прогресс: {progress:.1f}%", end='\r')
        
        frame_count += 1
    
    cap.release()
    
    # Финальная статистика
    stats = {
        'total_frames': total_frames,
        'processed_frames': frame_count,
        'saved_frames': saved_count,
        'fps': fps,
        'duration_sec': duration_sec,
        'output_folder': output_folder
    }
    
    if verbose:
        print("\n" + "=" * 60)
        print("ОБРАБОТКА ЗАВЕРШЕНА")
        print("=" * 60)
        print(f"Всего кадров в видео: {total_frames}")
        print(f"Обработано кадров: {frame_count}")
        print(f"Сохранено кадров: {saved_count}")
        print(f"Путь к датасету: {output_folder}")
        print("=" * 60)
    
    return stats


def main():
    """
    Основная функция с аргументами командной строки.
    """
    parser = argparse.ArgumentParser(
        description="Нарезка видео на кадры (фильтрация размытия отключена)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  # Обработка локального файла:
  python pz2_video_to_frames.py --video my_video.mp4 --output my_dataset
  
  # С интервалом 0.5 сек:
  python pz2_video_to_frames.py --video my_video.mp4 --interval 0.5
  
  # Скачивание с YouTube и обработка:
  python pz2_video_to_frames.py --url "https://youtube.com/watch?v=..." --output youtube_dataset
        """
    )
    
    parser.add_argument('--video', type=str, help='Путь к локальному видеофайлу')
    parser.add_argument('--url', type=str, help='URL видео для скачивания (YouTube, RuTube и др.)')
    parser.add_argument('--output', type=str, default='dataset_frames', 
                       help='Папка для сохранения кадров (по умолчанию: dataset_frames)')
    parser.add_argument('--interval', type=float, default=1.0,
                       help='Интервал между кадрами в секундах (по умолчанию: 1.0)')
    parser.add_argument('--format', type=str, choices=['jpg', 'png'], default='jpg',
                       help='Формат сохранения кадров (по умолчанию: jpg)')
    parser.add_argument('--name', type=str, default=None,
                       help='Имя папки датасета (по умолчанию: timestamp)')
    
    args = parser.parse_args()
    
    # Определяем источник видео
    video_path = None
    
    if args.url:
        # Скачиваем видео
        video_path = "temp_download.mp4"
        if not download_video(args.url, video_path):
            print("Не удалось скачать видео")
            return
    elif args.video:
        video_path = args.video
        if not os.path.exists(video_path):
            print(f"Файл не найден: {video_path}")
            return
    else:
        print("Укажите --video (путь к файлу) или --url (ссылка на видео)")
        parser.print_help()
        return
    
    # Создаем папку для датасета
    output_folder = create_dataset_folder(args.output, args.name)
    
    try:
        # Обрабатываем видео (без фильтрации размытия)
        stats = process_video_to_dataset(
            video_path=video_path,
            output_folder=output_folder,
            time_interval_sec=args.interval,
            save_format=args.format,
            verbose=True
        )
        
        # Удаляем временный файл если скачивали
        if args.url and os.path.exists(video_path):
            os.remove(video_path)
            print("Временный файл удален")
        
        print(f"\nГотово! Датасет сохранен в: {output_folder}")
        
    except Exception as e:
        print(f"Ошибка при обработке: {e}")
        raise


if __name__ == "__main__":
    main()