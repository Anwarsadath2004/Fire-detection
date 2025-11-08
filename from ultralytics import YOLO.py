from ultralytics import YOLO
import cv2
import time

# -------- Settings --------
MODEL_PATH = r"C:\Users\anwar sadath\Coding programs\python codes\fire\best.pt"     # YOLO model path
SOURCE = 0                  # 0 = default webcam
CONF_THRESHOLD = 0.6        # Confidence threshold
IOU = 0.45
PRINT_DELAY = 2.5           # seconds between terminal prints
FRAME_DELAY = 0.8           # seconds to wait between frames (controls speed)
# ---------------------------

print("Loading YOLO model...")
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(SOURCE)
if not cap.isOpened():
    raise RuntimeError(f"Could not open video source {SOURCE}")

print("Camera started. Press 'q' to quit.")

fire_last_state = False
last_print_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame, conf=CONF_THRESHOLD, iou=IOU)
    fire_detected = False

    for r in results:
        for b in r.boxes:
            conf = float(b.conf[0])
            if conf >= CONF_THRESHOLD:
                x1, y1, x2, y2 = b.xyxy[0].int().tolist()
                label = f"Fire {conf:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, label, (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                fire_detected = True

    current_time = time.time()
    if fire_detected and not fire_last_state:
        print("🔥 FIRE DETECTED!")
        last_print_time = current_time
    elif not fire_detected and fire_last_state:
        print("Fire cleared.")
        last_print_time = current_time
    elif current_time - last_print_time > PRINT_DELAY:
        status = "🔥 FIRE DETECTED" if fire_detected else "No fire detected"
        print(status)
        last_print_time = current_time

    fire_last_state = fire_detected

    cv2.imshow("🔥 Fire Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:  # 'q' or ESC to quit
        print("Exiting...")
        break

    # 🕒 Add a small delay to slow down the loop
    time.sleep(FRAME_DELAY)

cap.release()
cv2.destroyAllWindows()
print("Camera stopped.")
