import cv2
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class FacePoseResult:
    is_valid: bool
    pose_name: str = "unknown"
    confidence: float = 0.0
    bbox: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)


class FacePoseValidator:
    def __init__(self, min_confidence: float = 0.7):
        self.min_confidence = min_confidence
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

    def validate(self, frame) -> FacePoseResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80),
        )

        if len(faces) == 0:
            return FacePoseResult(is_valid=False, pose_name="no_face", confidence=0.0, bbox=None)

        # Tomar el rostro más grande detectado
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        (x, y, w, h) = [int(v) for v in faces[0]]

        height, width = frame.shape[:2]
        center_x = x + w / 2.0
        center_y = y + h / 2.0

        # Desplazamiento normalizado respecto al centro del encuadre (-0.5 a 0.5)
        offset_x = (center_x - (width / 2.0)) / width
        offset_y = (center_y - (height / 2.0)) / height

        # Evaluar primero desplazamientos pronunciados en X o Y
        if abs(offset_x) < 0.09 and abs(offset_y) < 0.09:
            pose_name = "frente"
            confidence = 0.92
        elif abs(offset_x) >= abs(offset_y):
            if offset_x < -0.09:
                pose_name = "izquierda"
                confidence = 0.85
            else:
                pose_name = "derecha"
                confidence = 0.85
        else:
            if offset_y < -0.08:
                pose_name = "arriba"
                confidence = 0.83
            else:
                pose_name = "abajo"
                confidence = 0.83

        return FacePoseResult(
            is_valid=(confidence >= self.min_confidence),
            pose_name=pose_name,
            confidence=confidence,
            bbox=(x, y, w, h),
        )