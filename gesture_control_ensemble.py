import cv2
import mediapipe as mp
import numpy as np
import torch
from torch_geometric.data import Data
from models import *

import socket   ### UDP 추가

# -----------------------------
# [USER CONFIG] 설정 영역
# -----------------------------
MODEL_NAME_1 = "MLP"
MODEL_NAME_2 = "GT2"

MODEL_PATH_1 = f"C:/project/IR/models/best_{MODEL_NAME_1}_norm1_aug1.pt"
MODEL_PATH_2 = f"C:/project/IR/models/best_{MODEL_NAME_2}_norm1_aug1.pt"


USE_ROI = False     # 중앙 박스 크롭
USE_KALMAN = True   # 칼만 필터
USE_ALIGNMENT = True  # 회전 보정

CAM_ID = 0
CONFIDENCE_TH = 0.5
CLASS_NAMES = ["BACK", "GO", "LEFT", "RIGHT", "STOP"]

# -----------------------------
# [UDP CONFIG] — WSL2로 제스처 전송
# -----------------------------
WSL_IP = "192.168.1.77"  # ← 본인 WSL2 eth0 IP
UDP_PORT = 5005
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


# -----------------------------
# [1] 칼만 필터 클래스
# -----------------------------
class LandmarkKalmanFilter:
    def __init__(self):
        self.kalman = cv2.KalmanFilter(63, 63)
        self.kalman.measurementMatrix = np.eye(63, dtype=np.float32)
        self.kalman.transitionMatrix = np.eye(63, dtype=np.float32)
        self.kalman.processNoiseCov = np.eye(63, dtype=np.float32) * 0.03
        self.kalman.measurementNoiseCov = np.eye(63, dtype=np.float32) * 0.1
        self.first_detected = False

    def update(self, landmarks):
        measurement = np.array(landmarks, dtype=np.float32).flatten().reshape(-1, 1)

        if not self.first_detected:
            self.kalman.statePre = measurement
            self.kalman.statePost = measurement
            self.first_detected = True
        
        self.kalman.predict()
        corrected = self.kalman.correct(measurement)
        return corrected.reshape(21, 3).tolist()


kf = LandmarkKalmanFilter()


# -----------------------------
# [2] 모델 로드
# -----------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_model(name):
    if name == "MLP": return MLP()
    if name == "CNN": return CNN()
    if name == "GCN": return GCN()
    if name == "GAT": return GAT()
    if name == "SAGE": return SAGE()
    if name == "GIN": return GIN()
    if name == "GINE": return GINE()
    if name == "GCNII": return GCNII()
    if name == "GT1": return GraphTransformerV1()
    if name == "GT2": return GraphTransformerV2()
    if name == "GT3": return GraphTransformerV3()
    raise ValueError(f"Unknown model name: {name}")


print("[Init] Loading Ensemble Models...")

model_1 = load_model(MODEL_NAME_1).to(device)
model_2 = load_model(MODEL_NAME_2).to(device)

model_1.load_state_dict(torch.load(MODEL_PATH_1, map_location=device))
model_2.load_state_dict(torch.load(MODEL_PATH_2, map_location=device))

model_1.eval()
model_2.eval()

print("[OK] MLP + GT2 앙상블 모델 로딩 완료")


# -----------------------------
# [3] MediaPipe 준비 & 전처리
# -----------------------------
mp_hands = mp.solutions.hands
mp_connections = mp_hands.HAND_CONNECTIONS
edges = np.array(list(mp_connections)).T
edge_index = torch.tensor(edges, dtype=torch.long).to(device)


def get_edge_attr(x_tensor, edge_index):
    src_idx = edge_index[0]
    dst_idx = edge_index[1]
    return x_tensor[dst_idx] - x_tensor[src_idx]


def pre_process_landmarks(lm_list):
    lm_arr = np.array(lm_list, dtype=np.float32)

    wrist = lm_arr[0]
    lm_arr = lm_arr - wrist

    # 회전 정렬
    if USE_ALIGNMENT:
        vec = lm_arr[9]
        angle = np.arctan2(vec[1], vec[0])
        rot_angle = -np.pi/2 - angle
        c, s = np.cos(rot_angle), np.sin(rot_angle)
        R = np.array([[c,-s,0], [s,c,0], [0,0,1]], dtype=np.float32)
        lm_arr = lm_arr @ R.T

    # 정규화
    max_val = np.abs(lm_arr).max()
    if max_val > 0:
        lm_arr /= max_val

    return lm_arr


# -----------------------------
# [4] 메인 루프
# -----------------------------
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=CONFIDENCE_TH,
    min_tracking_confidence=CONFIDENCE_TH
)

cap = cv2.VideoCapture(CAM_ID, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("카메라 오류: 열 수 없음")
    exit()

print(f"시스템 시작! (ROI={USE_ROI}, Kalman={USE_KALMAN}, Align={USE_ALIGNMENT})")


while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # -------------------------------
    # ROI 처리
    # -------------------------------
    if USE_ROI:
        roi_size = 400
        cx, cy = w//2, h//2
        x1 = max(cx - roi_size//2, 0)
        y1 = max(cy - roi_size//2, 0)
        x2 = min(cx + roi_size//2, w)
        y2 = min(cy + roi_size//2, h)

        frame_input = frame[y1:y2, x1:x2].copy()
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,255),2)
    else:
        frame_input = frame.copy()
        x1, y1 = 0, 0

    # -------------------------------
    # MediaPipe 손 인식
    # -------------------------------
    rgb = cv2.cvtColor(frame_input, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    gesture_text = ""
    conf_text = ""
    color = (0, 0, 255)

    if result.multi_hand_landmarks:

        raw = [[lm.x, lm.y, lm.z] for lm in result.multi_hand_landmarks[0].landmark]

        if USE_KALMAN:
            lm_list = kf.update(raw)
        else:
            lm_list = raw

        lm_arr = pre_process_landmarks(lm_list)
        x_tensor = torch.tensor(lm_arr, dtype=torch.float).to(device)

        # ---------------------------------------
        # [A] MLP + GT2 앙상블 추론
        # ---------------------------------------
        try:
            with torch.no_grad():

                # ===== MLP =====
                pred1 = model_1(x_tensor.view(1, -1))
                conf1 = float(torch.softmax(pred1, dim=1).max())
                cls1 = int(pred1.argmax(1))

                # ===== GT2 =====
                e_attr = get_edge_attr(x_tensor, edge_index)
                data_gt2 = Data(x=x_tensor, edge_index=edge_index, edge_attr=e_attr)
                pred2 = model_2(data_gt2)
                conf2 = float(torch.softmax(pred2, dim=1).max())
                cls2 = int(pred2.argmax(1))

                # ===== 더 확신 높은 모델 선택 =====
                if conf2 > conf1:
                    final_cls = cls2
                    final_conf = conf2
                    used_model = "GT2"
                else:
                    final_cls = cls1
                    final_conf = conf1
                    used_model = "MLP"

                gesture_text = CLASS_NAMES[final_cls]
                conf_text = f"({final_conf*100:.0f}%, {used_model})"

                if final_conf > 0.7:
                    color = (0,255,0)

                # UDP 전송
                sock.sendto(gesture_text.encode(), (WSL_IP, UDP_PORT))

        except Exception as e:
            print(f"Inference Error: {e}")
            gesture_text = "ERR"


        # -------------------------------
        # 화면 렌더링
        # -------------------------------
        roi_h, roi_w, _ = frame_input.shape

        for i, p in enumerate(lm_list):
            if USE_ROI:
                px = int(p[0] * roi_w) + x1
                py = int(p[1] * roi_h) + y1
            else:
                px = int(p[0] * w)
                py = int(p[1] * h)

            cv2.circle(frame, (px, py), 4, (0,255,0), -1)

        for c in mp_connections:
            s, t = c
            p1 = lm_list[s]
            p2 = lm_list[t]

            if USE_ROI:
                x_s = int(p1[0]*roi_w) + x1
                y_s = int(p1[1]*roi_h) + y1
                x_e = int(p2[0]*roi_w) + x1
                y_e = int(p2[1]*roi_h) + y1
            else:
                x_s = int(p1[0]*w)
                y_s = int(p1[1]*h)
                x_e = int(p2[0]*w)
                y_e = int(p2[1]*h)

            cv2.line(frame, (x_s,y_s), (x_e,y_e), (0,255,0), 2)

        cv2.putText(frame, f"{gesture_text} {conf_text}",
                    (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5, color, 3)

    else:
        kf.first_detected = False

    cv2.imshow("Hand Gesture Recognition", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
