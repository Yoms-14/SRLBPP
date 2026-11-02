import cv2
from dataclasses import dataclass

@dataclass
class FacePoseResult:
    is_valid: bool
    pose_name: str = "unknown"
    confidence: float = 0.0

class FacePoseValidator:
    def __init__(self, min_confidence: float = 0.7):
        self.min_confidence = min_confidence
        # Cargar el clasificador de rostros integrado en OpenCV
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

    def validate(self, frame) -> FacePoseResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detección de rostros en escala de grises
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )

        if len(faces) == 0:
            return FacePoseResult(is_valid=False, pose_name="no_face", confidence=0.0)

        # Tomar el rostro principal detectado
        (x, y, w, h) = faces[0]
        
        height, width = frame.shape[:2]
        center_x = x + w / 2.0
        frame_center_x = width / 2.0

        # Lógica de estimación de posición basada en el desplazamiento horizontal del rostro
        offset_x = (center_x - frame_center_x) / width

        if abs(offset_x) < 0.12:
            pose_name = "frente"
            confidence = 0.90
        elif offset_x < -0.12:
            pose_name = "izquierda"
            confidence = 0.82
        else:
            pose_name = "derecha"
            confidence = 0.82

        return FacePoseResult(
            is_valid=(confidence >= self.min_confidence),
            pose_name=pose_name,
            confidence=confidence,
        )