import cv2

cap = cv2.VideoCapture("61967040-f902-4472-830a-fe4d3df0e341.mp4")
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.set(cv2.CAP_PROP_POS_FRAMES, total - 1)  # перемотка на последний кадр
ret, frame = cap.read()
print(f"Последний кадр прочитан: {ret}")
cap.release()