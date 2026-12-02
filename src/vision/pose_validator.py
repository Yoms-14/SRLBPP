import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np

YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"


def _ensure_yunet_model() -> str:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not YUNET_PATH.exists():
        print("[FacePoseValidator] Descargando modelo YuNet de OpenCV (~300 KB)...")
        urllib.request.urlretrieve(YUNET_URL, str(YUNET_PATH))
    return str(YUNET_PATH)


@dataclass
class FacePoseResult:
    is_valid: bool
    pose_name: str = "no_face"
    confidence: float = 0.0
    face_bbox: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)
    face_landmarks: Optional[np.ndarray] = None  # Fila cruda de YuNet (15 valores)


class FacePoseValidator:
    def __init__(self, min_confidence: float = 0.75):
        self.min_confidence = min_confidence
        model_path = _ensure_yunet_model()
        self.detector = cv2.FaceDetectorYN.create(
            model=model_path,
            config="",
            input_size=(320, 320),
            score_threshold=min_confidence,
            nms_threshold=0.3,
            top_k=5000,
        )

    def validate(self, frame: np.ndarray) -> FacePoseResult:
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)

        if faces is None or len(faces) == 0:
            return FacePoseResult(is_valid=False, pose_name="no_face", confidence=0.0)

        # Tomar el rostro más grande en pantalla
        face = max(faces, key=lambda f: f[2] * f[3])
        x, y, fw, fh = int(face[0]), int(face[1]), int(face[2]), int(face[3])
        score = float(face[14])

        # Asegurar coordenadas dentro de los límites de la imagen
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + fw), min(h, y + fh)
        bbox = (x1, y1, x2 - x1, y2 - y1)

        if bbox[2] < 80 or bbox[3] < 80:
            return FacePoseResult(
                is_valid=False,
                pose_name="muy_lejos",
                confidence=score,
                face_bbox=bbox,
                face_landmarks=face,
            )

        # 1. Verificar centrado horizontal en la cámara
        offset_x = abs((x1 + bbox[2] / 2.0) - (w / 2.0)) / w
        if offset_x > 0.22:
            return FacePoseResult(
                is_valid=False,
                pose_name="fuera_de_centro",
                confidence=score,
                face_bbox=bbox,
                face_landmarks=face,
            )

        # 2. Clasificar orientación (3 poses: frente, izquierda, derecha) usando YuNet
        re_x = float(face[4])
        le_x = float(face[6])
        nose_x = float(face[8])

        eye_dist = abs(le_x - re_x)
        if eye_dist < 1e-5:
            return FacePoseResult(
                is_valid=False,
                pose_name="no_frontal",
                confidence=score,
                face_bbox=bbox,
                face_landmarks=face,
            )

        eyes_center_x = (re_x + le_x) / 2.0

        # Yaw con signo (en imagen espejada: negativo = izquierda, positivo = derecha)
        signed_yaw = (nose_x - eyes_center_x) / eye_dist

        if signed_yaw < -0.22:
            pose_name = "izquierda"
        elif signed_yaw > 0.22:
            pose_name = "derecha"
        else:
            pose_name = "frente"

        return FacePoseResult(
            is_valid=True,
            pose_name=pose_name,
            confidence=score,
            face_bbox=bbox,
            face_landmarks=face,
        )