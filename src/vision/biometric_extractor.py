import cv2
import numpy as np
from typing import Optional, List

class BiometricExtractor:
    def __init__(self, model_name: str = "OpenCV-Native"):
        self.model_name = model_name
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

    def extract_embedding(self, frame) -> Optional[List[float]]:
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detectar rostro para el recorte biométrico
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(50, 50)
            )

            if len(faces) == 0:
                return None

            # Tomar el rostro principal
            (x, y, w, h) = faces[0]
            face_roi = gray[y:y+h, x:x+w]

            if face_roi.size == 0:
                return None

            # Normalización y estandarización a tamaño fijo (64x64 píxeles)
            face_resized = cv2.resize(face_roi, (64, 64))

            # Aplanar la matriz en un vector de características y aplicar normalización L2
            embedding = face_resized.flatten().astype(np.float32)
            norm = np.linalg.norm(embedding)
            
            if norm > 0:
                embedding = embedding / norm

            return embedding.tolist()

        except Exception as exc:
            print(f"[BiometricExtractor] Error: {exc}")
            return None