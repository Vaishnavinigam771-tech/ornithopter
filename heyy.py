import cv2
import numpy as np
import random
from ultralytics import YOLO

# ================= YOLO =================
model = YOLO("yolov8n.pt")
COCO = model.names

# ================= BIRD STATES =================
SCAN, PATROL, GLIDE, TRACK, ESCAPE, REST = range(6)
state = SCAN

# ================= ENERGY =================
energy = 1.0   # bird stamina

# ================= PID =================
class PID:
    def __init__(self, kp, ki, kd):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.prev = 0
        self.sum = 0

    def compute(self, e):
        self.sum += e
        out = self.kp*e + self.ki*self.sum + self.kd*(e - self.prev)
        self.prev = e
        return out

pitch_pid = PID(0.7, 0.02, 0.15)
yaw_pid   = PID(0.5, 0.01, 0.1)
throttle_pid = PID(0.6, 0.02, 0.1)

# ================= DEFENCE OBJECTS =================
THREAT = ["person", "car", "truck", "bus", "motorcycle"]
OBSTACLE = ["tree", "pole", "bench", "chair", "building"]

# ================= CAMERA =================
cap = cv2.VideoCapture(1)

scan_angle = 0
scan_dir = 1

print("🦅 AUTONOMOUS ORNITHOPTER ACTIVE")

# ================= MAIN LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    results = model(frame, stream=True)

    threat_found = False
    obstacle_found = False
    target_x, target_y = w//2, h//2
    detected = []

    # -------- DETECTION --------
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            name = COCO[cls]
            conf = float(box.conf[0])

            if conf > 0.5:
                detected.append(name)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2)//2
                cy = (y1 + y2)//2

                if name in THREAT:
                    threat_found = True
                    target_x = cx
                    target_y = cy

                if name in OBSTACLE:
                    obstacle_found = True

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, name, (x1, y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # -------- DECISION MAKING --------
    direction = "FORWARD"
    if obstacle_found:
        state = ESCAPE
    elif threat_found:
        state = TRACK
    elif energy < 0.3:
        state = GLIDE
    else:
        state = PATROL

    # -------- DIRECTION LOGIC --------
    if state == TRACK:
        # horizontal movement
        if target_x < w//3:
            direction = "LEFT"
        elif target_x > 2*w//3:
            direction = "RIGHT"
        # vertical movement
        if target_y < h//3:
            direction += " & UP"
        elif target_y > 2*h//3:
            direction += " & DOWN"
    elif state == ESCAPE:
        # move opposite of obstacle
        direction = random.choice(["LEFT","RIGHT","UP","DOWN","FORWARD"])
    elif state == SCAN:
        direction = "SCANNING"
    elif state == PATROL:
        direction = "FORWARD"
    elif state == GLIDE:
        direction = "GLIDING"
    elif state == REST:
        direction = "RESTING"

    # -------- DISPLAY --------
    names = ["SCAN","PATROL","GLIDE","TRACK","ESCAPE","REST"]
    cv2.putText(frame,f"MODE: {names[state]}",(20,40),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
    cv2.putText(frame,f"ENERGY: {energy:.2f}",(20,70),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,0,0),2)
    cv2.putText(frame,f"DIRECTION: {direction}",(20,100),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)

    cv2.imshow("AUTONOMOUS ORNITHOPTER", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
print("🛑 ORNITHOPTER LANDED")