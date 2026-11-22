import argparse
import sys

import cv2


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Проверка чтения первого и последнего кадров видео через cv2.'
    )
    parser.add_argument('video', help='путь к видеофайлу')
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f'Не удалось открыть видео: {args.video}')
        return 1

    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            print(f'Не удалось определить число кадров: {args.video}')
            return 1

        ret_first, _ = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, total - 1)  # перемотка на последний кадр
        ret_last, _ = cap.read()
    finally:
        cap.release()

    print(f'Первый кадр прочитан: {ret_first}')
    print(f'Последний кадр прочитан: {ret_last}')
    return 0 if ret_first and ret_last else 1


if __name__ == '__main__':
    sys.exit(main())
