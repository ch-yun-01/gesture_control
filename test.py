import cv2
import numpy as np
import torch
import mediapipe as mp
from models import *

# ---------------------------------------
# 옵션
# ---------------------------------------
use_roi = False
use_kalman = False
model_name = "GAT"
model_path = "C:\project\IR\models\best_GAT_norm1_aug1.pt"

# ---------------------------------------
# 카메라 (Windows용)
# ---------------------------------------
# cv2.CAP_DSHOW 옵션을 추가합니다.
import cv2

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
print("Opened:", cap.isOpened())

for i in range(10):
    ret, frame = cap.read()
    print(i, ret, None if frame is None else frame.shape)
# ---------------------------------------
# Kalman Filter
# ---------------------------------------
class KalmanBoxTracker:
    def __init__(self):
        self.x = np.zeros((8,1))
        self.P = np.eye(8) * 40

        dt = 1.
        self.F = np.array([
            [1,0,0,0,dt,0,0,0],
            [0,1,0,0,0,dt,0,0],
            [0,0,1,0,0,0,dt,0],
            [0,0,0,1,0,0,0,dt],
            [0,0,0,0,1,0,0,0],
            [0,0,0,0,0,1,0,0],
            [0,0,0,0,0,0,1,0],
            [0,0,0,0,0,0,0,1]
        ])
        self.H = np.eye(4,8)
        self.R = np.eye(4) * 5
        self.Q = np.eye(8)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:4]

    def update(self, z):
        z = np.reshape(z, (4,1))
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P
        return self.x[:4]

kalman = KalmanBoxTracker()

# ---------------------------------------
# ROI Crop
# ---------------------------------------
def crop_roi(frame, box):
    x,y,w,h = [int(v) for v in box]
    x = max(0,x)
    y = max(0,y)
    w = max(1,w)
    h = max(1,h)
    return frame[y:y+h, x:x+w]

# ---------------------------------------
# 모델 로딩
# ---------------------------------------
def load_model(name, path):
    table = {
        "MLP": MLP(), "CNN": CNN(), "GCN": GCN(),
        "GAT": GAT(), "GIN": GIN(), "GINE": GINE(),
        "SAGE": SAGE(), "GCNII": GCNII(),
        "GT1": GraphTransformerV1(),
        "GT2": GraphTransformerV2(),
        "GT3": GraphTransformerV3(),
    }
    model = table[name]
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

model = load_model(model_name, model_path)

# ---------------------------------------
# Mediapipe 준비
# ---------------------------------------
mp_hands = mp.solutions.hands

def preprocess_landmarks(points):
    arr = np.array(points).flatten()
    return torch.tensor(arr).float().unsqueeze(0)

# ---------------------------------------
# 메인 루프
# ---------------------------------------
first_frame = True

with mp_hands.Hands(
    max_num_hands=1,
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # ★ 첫 프레임에서는 ROI 사용 금지(창 freeze 방지)
        if first_frame:
            use_roi_safe = False
        else:
            use_roi_safe = use_roi

        H, W, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        display = frame.copy()

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0]

            xs, ys = [], []
            points = []

            for i in range(21):
                x = lm.landmark[i].x * W
                y = lm.landmark[i].y * H
                xs.append(x)
                ys.append(y)
                points.append([x,y,0])

            # bbox
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            raw = np.array([
                min_x - 20,
                min_y - 20,
                (max_x-min_x) + 40,
                (max_y-min_y) + 40
            ])

            # Kalman
            if use_kalman:
                kalman.predict()
                bbox = kalman.update(raw).flatten()
            else:
                bbox = raw

            # ROI
            if use_roi_safe:
                crop = crop_roi(frame, bbox)
                if crop.size > 0:
                    display = crop

            # 모델 입력
            X = preprocess_landmarks(points)
            scores = model(X)
            pred = scores.argmax(dim=1).item()

            label = ["GO","BACK","LEFT","RIGHT","STOP"][pred]
            cv2.putText(display, label, (10,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2,(0,255,0),2)

        cv2.imshow("GestureTest_Windows", display)
        first_frame = False

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
