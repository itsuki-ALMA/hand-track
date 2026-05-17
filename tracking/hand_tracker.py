import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import time
import math
import numpy as np
import pyautogui

# Importes para controle de volume no Windows
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

class HandTracker:

    def __init__(self):
        # Configuração do modelo Task
        model_path = os.path.join(os.path.dirname(__file__), 'hand_landmarker.task')
        
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.detector = vision.HandLandmarker.create_from_options(options)

        # Estado para suavização e persistência
        self.prev_landmarks = {}   
        self.lost_frames = {"Left": 0, "Right": 0}      
        self.max_lost_frames = 10  
        self.alpha = 0.4           

        # Configuração de Áudio
        try:
            import comtypes
            comtypes.CoInitialize() 
            device = AudioUtilities.GetSpeakers()
            self.volume = device.EndpointVolume
            self.vol_range = self.volume.GetVolumeRange() 
            self.min_vol = self.vol_range[0]
            self.max_vol = self.vol_range[1]
        except Exception as e:
            print(f"Erro ao inicializar áudio: {e}")
            self.volume = None

        # Configuração do Mouse
        self.screen_w, self.screen_h = pyautogui.size()
        pyautogui.FAILSAFE = False 
        pyautogui.PAUSE = 0 # REMOVE O DELAY PADRÃO (O "TRAVADO")
        self.mouse_smooth_x, self.mouse_smooth_y = 0, 0
        self.mouse_alpha = 0.8 # Resposta ultra-rápida para o mouse

        # Paleta de cores para os 21 pontos (BGR)
        self.colors = [
            (255, 255, 255), (0, 0, 255), (0, 0, 255), (0, 0, 255), (0, 0, 255),
            (0, 255, 255), (0, 255, 255), (0, 255, 255), (0, 255, 255),
            (0, 255, 0), (0, 255, 0), (0, 255, 0), (0, 255, 0),
            (255, 0, 0), (255, 0, 0), (255, 0, 0), (255, 0, 0),
            (255, 0, 255), (255, 0, 255), (255, 0, 255), (255, 0, 255)
        ]

    def process(self, frame):
        h, w, _ = frame.shape
        cv2.line(frame, (w // 2, 0), (w // 2, h), (255, 255, 255), 1)
        cv2.line(frame, (0, h // 2), (w, h // 2), (255, 255, 255), 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(time.time() * 1000)

        detection_result = self.detector.detect_for_video(mp_image, timestamp_ms)

        detected_sides = []
        final_hands_to_draw = []

        if detection_result.hand_landmarks:
            for i, hand_landmarks in enumerate(detection_result.hand_landmarks):
                side = detection_result.handedness[i][0].category_name
                detected_sides.append(side)
                self.lost_frames[side] = 0
                
                prev_points = self.prev_landmarks.get(side, None)
                new_points_raw = []
                processed_points = []

                for idx, landmark in enumerate(hand_landmarks):
                    nx, ny = landmark.x * w, landmark.y * h
                    if prev_points and len(prev_points) > idx:
                        px, py = prev_points[idx]
                        sx = self.alpha * nx + (1 - self.alpha) * px
                        sy = self.alpha * ny + (1 - self.alpha) * py
                    else:
                        sx, sy = nx, ny
                    new_points_raw.append((sx, sy))
                    processed_points.append({"id": idx, "x": int(sx), "y": int(sy)})

                self.prev_landmarks[side] = new_points_raw
                final_hands_to_draw.append((side, processed_points, False))

                # GESTO DE VOLUME (Mão Direita + Formato C)
                if side == "Right" and self.volume:
                    m_encolhido = hand_landmarks[12].y > hand_landmarks[10].y
                    a_encolhido = hand_landmarks[16].y > hand_landmarks[14].y
                    min_encolhido = hand_landmarks[20].y > hand_landmarks[18].y

                    if m_encolhido and a_encolhido and min_encolhido:
                        t, i_pt = processed_points[4], processed_points[8]
                        dist = math.hypot(i_pt['x'] - t['x'], i_pt['y'] - t['y'])
                        vol = np.interp(dist, [30, 200], [self.min_vol, self.max_vol])
                        vol_bar = np.interp(dist, [30, 200], [400, 150])
                        vol_per = np.interp(dist, [30, 200], [0, 100])
                        try:
                            self.volume.SetMasterVolumeLevel(vol, None)
                            cv2.line(frame, (t['x'], t['y']), (i_pt['x'], i_pt['y']), (255, 0, 255), 3)
                            cv2.rectangle(frame, (50, 150), (85, 400), (0, 255, 0), 3)
                            cv2.rectangle(frame, (50, int(vol_bar)), (85, 400), (0, 255, 0), cv2.FILLED)
                            cv2.putText(frame, f'VOLUME: {int(vol_per)}%', (40, 450), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 3)
                        except: pass

                # GESTO DE MOUSE (Mão Esquerda + Indicador Apontado)
                if side == "Left":
                    # Indicador (8) esticado, outros encolhidos
                    i_esticado = hand_landmarks[8].y < hand_landmarks[6].y
                    m_encolhido = hand_landmarks[12].y > hand_landmarks[10].y
                    a_encolhido = hand_landmarks[16].y > hand_landmarks[14].y
                    min_encolhido = hand_landmarks[20].y > hand_landmarks[18].y

                    if i_esticado and m_encolhido and a_encolhido and min_encolhido:
                        # Pegamos a posição bruta para o mouse ser mais rápido
                        raw_idx_x, raw_idx_y = hand_landmarks[8].x, hand_landmarks[8].y
                        
                        # Mapear coordenadas (0.2 a 0.8 do frame para 100% da tela)
                        target_x = np.interp(raw_idx_x, [0.2, 0.8], [0, self.screen_w])
                        target_y = np.interp(raw_idx_y, [0.2, 0.8], [0, self.screen_h])
                        
                        # Inverter X (efeito espelho)
                        target_x = self.screen_w - target_x
                        
                        # Suavização rápida exclusiva para o mouse
                        self.mouse_smooth_x = self.mouse_alpha * target_x + (1 - self.mouse_alpha) * self.mouse_smooth_x
                        self.mouse_smooth_y = self.mouse_alpha * target_y + (1 - self.mouse_alpha) * self.mouse_smooth_y
                        
                        pyautogui.moveTo(int(self.mouse_smooth_x), int(self.mouse_smooth_y), _pause=False)
                        
                        cv2.circle(frame, (processed_points[8]['x'], processed_points[8]['y']), 15, (255, 255, 255), 2)
                        cv2.putText(frame, "MODO MOUSE", (processed_points[8]['x'], processed_points[8]['y'] - 40), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        for side in ["Left", "Right"]:
            if side not in detected_sides and side in self.prev_landmarks:
                self.lost_frames[side] += 1
                if self.lost_frames[side] <= self.max_lost_frames:
                    prev_pts = self.prev_landmarks[side]
                    persistent_points = [{"id": idx, "x": int(p[0]), "y": int(p[1])} for idx, p in enumerate(prev_pts)]
                    final_hands_to_draw.append((side, persistent_points, True))
                else:
                    self.lost_frames[side] = 0
                    del self.prev_landmarks[side]

        landmarks_list = []
        for side, points, is_mem in final_hands_to_draw:
            wx, wy = points[0]["x"], points[0]["y"]
            q_h = "Superior" if wy < h // 2 else "Inferior"
            q_w = "Esq" if wx < w // 2 else "Dir"
            quad = f"{q_h} {q_w}"
            for p in points:
                color = self.colors[p["id"]]
                if is_mem: color = (color[0]//2, color[1]//2, color[2]//2)
                cv2.circle(frame, (p["x"], p["y"]), 6, color, -1)
                cv2.circle(frame, (p["x"], p["y"]), 6, (0, 0, 0), 1)
            status = " [MEMORIA]" if is_mem else ""
            cv2.putText(frame, f"{side}{status} - {quad}", (wx, wy - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            landmarks_list.append(points)

        return frame, landmarks_list