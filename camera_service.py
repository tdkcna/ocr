import cv2
import time
from ultralytics import YOLO

# your trained/custom plate detector
model = YOLO("runs/detect/train/weights/best.pt")

# open pc webcam
cap = cv2.VideoCapture(0)

last_capture = 0
cooldown = 3  # seconds

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])

            if conf < 0.8:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # draw rectangle
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

            now = time.time()

            # avoid duplicates
            if now - last_capture > cooldown:
                crop = frame[y1:y2, x1:x2]

                filename = f"plate_{int(now)}.jpg"
                cv2.imwrite(filename, crop)

                print("Saved:", filename)


                last_capture = now

    cv2.imshow("Live Plate Detection", frame)

    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()