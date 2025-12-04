import cv2
import mediapipe as mp
import math
import numpy as np
import copy
import socket

# --- [설정] 소켓 통신 (젯슨 등과 연결 시 사용) ---
# client_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
# client_socket.connect(("192.168.0.XX", 9999)) # 타겟 IP 설정 필요

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
cap = cv2.VideoCapture(0)

# 랜드마크 번호
tip_ids = [4, 8, 12, 16, 20]

def pre_process_landmark(landmark_list):
    """
    랜드마크를 회전 보정 및 정규화하여 반환하는 함수
    :param landmark_list: 미디어파이프 랜드마크 객체 리스트
    :return: 보정된 [x, y] 리스트
    """
    temp_landmark_list = copy.deepcopy(landmark_list)
    
    # 1. 랜드마크를 리스트로 변환 (상대 좌표 유지)
    base_x, base_y = 0, 0
    lm_list = []
    for id, lm in enumerate(temp_landmark_list.landmark):
        lm_list.append([lm.x, lm.y])
        if id == 0: # 손목 좌표 저장
            base_x, base_y = lm.x, lm.y

    # 2. 상대 좌표로 변환 (손목을 0,0으로 이동)
    for lm in lm_list:
        lm[0] -= base_x
        lm[1] -= base_y

    # 3. 회전 보정 (손목(0) -> 중지 뿌리(9) 벡터가 Y축과 평행하도록)
    # 현재 손의 각도 계산 (atan2(y, x))
    # 중지 뿌리(9번) 좌표 사용
    radian = math.atan2(lm_list[9][1], lm_list[9][0])
    
    # 회전해야 할 각도: 현재 각도 - (-90도(수직상방)) 
    # 즉, 손을 수학적 -90도(화면상 위쪽) 방향으로 맞춤
    # 화면 좌표계는 아래가 y+, 위가 y- 이므로 -math.pi/2 가 위쪽
    angle = radian - (-math.pi / 2) 
    
    # 회전 변환 적용
    cos_val = math.cos(angle)
    sin_val = math.sin(angle)
    
    new_lm_list = []
    for lm in lm_list:
        new_x = lm[0] * cos_val - lm[1] * sin_val
        new_y = lm[0] * sin_val + lm[1] * cos_val
        new_lm_list.append([new_x, new_y])

    # 4. 정규화 (최대 거리를 1로 맞춤 - 스케일링)
    max_value = 0
    for lm in new_lm_list:
        max_value = max(max_value, abs(lm[0]), abs(lm[1]))
        
    if max_value > 0:
        def normalize_(n):
            return n / max_value
        
        # 리스트 내의 모든 좌표 정규화
        new_lm_list = list(map(lambda k: [normalize_(k[0]), normalize_(k[1])], new_lm_list))

    return new_lm_list

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.flip(frame, 1)
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    command = "STOP"

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            
            # --- [핵심] 전처리 함수 호출 ---
            # 이제 'processed_lm'은 손이 기울어져도 항상 똑바로 선 상태의 좌표를 가짐
            processed_lm = pre_process_landmark(hand_landmarks)
            
            fingers = []

            # 1. 엄지 손가락 판별
            # 회전 보정 후에는 손이 수직으로 서 있으므로, 엄지가 '옆으로(x축)' 펴졌는지 확인하기 쉬움
            # 오른손/왼손에 따라 엄지 방향이 다르지만, 여기선 단순화하여 x좌표 차이로 판단
            # 4번(엄지끝)이 3번(관절)보다 x축으로 멀리 떨어져 있으면 펴진 것으로 간주
            if abs(processed_lm[tip_ids[0]][0]) > abs(processed_lm[tip_ids[0] - 1][0]):
                 # 추가로 엄지가 너무 아래(y축)로 내려가 있지 않은지 확인하면 더 정확함
                 fingers.append(1)
            else:
                 fingers.append(0)

            # 2. 나머지 손가락 4개 (검지~소지) 판별
            # 회전 보정 덕분에 "y좌표가 작으면(위로 가면) 펴진 것"이라는 로직이
            # 손을 기울여도 항상 성립함.
            for id in range(1, 5):
                if processed_lm[tip_ids[id]][1] < processed_lm[tip_ids[id] - 2][1]:
                    fingers.append(1)
                else:
                    fingers.append(0)

            # 3. 명령 매핑 (이전과 동일)
            # fingers = [엄지, 검지, 중지, 약지, 소지]
            
            if fingers == [1, 1, 1, 1, 1]:
                command = "BACK"
            elif fingers == [0, 0, 0, 0, 0]:
                command = "STOP"
            else:
                if fingers[1]==1 and fingers[2]==0 and fingers[3]==0 and fingers[4]==0:
                    command = "LEFT"
                elif fingers[1]==1 and fingers[2]==1 and fingers[3]==0 and fingers[4]==0:
                    command = "GO"
                elif fingers[1]==1 and fingers[2]==1 and fingers[3]==1 and fingers[4]==0:
                    command = "RIGHT"
                else:
                    command = "STOP"

            # (디버깅용) 보정된 좌표계에서의 검지 끝 위치 출력
            # print(f"Index Tip: {processed_lm[8]}")

    # 젯슨 전송
    try:
        # client_socket.sendall(command.encode())
        pass 
    except: break

    # 화면 표시
    cv2.putText(image, f"CMD: {command}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow('Remote', image)
    
    if cv2.waitKey(5) & 0xFF == 27: break

cap.release()
# client_socket.close()
cv2.destroyAllWindows()