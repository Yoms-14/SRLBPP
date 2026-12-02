import threading
import urllib.request
from pathlib import Path
from typing import Optional, List, Tuple
import cv2
import numpy as np

SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
SFACE_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"


def _ensure_sface_model() -> str:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not SFACE_PATH.exists():
        print("[BiometricExtractor] Descargando modelo SFace de OpenCV (~37 MB)...")
        urllib.request.urlretrieve(SFACE_URL, str(SFACE_PATH))
    return str(SFACE_PATH)


class BiometricExtractor:
    def __init__(self, cosine_threshold: float = 0.55):
        model_path = _ensure_sface_model()
        self.recognizer = cv2.FaceRecognizerSF.create(model=model_path, config="")
        # Umbral oficial de OpenCV SFace con alignCrop: >= 0.363 es la misma persona (0.55+ diferencia hermanos)
        self.cosine_threshold = cosine_threshold
        self._lock = threading.Lock()

    def extract_embedding(
        self,
        frame: np.ndarray,
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
        face_landmarks: Optional[np.ndarray] = None,
    ) -> Optional[List[float]]:
        """
        Extrae un vector biométrico de 128 dimensiones alineando el rostro con los 5 landmarks de YuNet.
        """
        try:
            with self._lock:
                if face_landmarks is not None:
                    # Alineación geométrica oficial de SFace (ojos, nariz y comisuras a 112x112)
                    face_aligned = self.recognizer.alignCrop(frame, face_landmarks)
                else:
                    if face_bbox is not None:
                        x, y, w, h = face_bbox
                        if w <= 0 or h <= 0:
                            return None
                        face_roi = frame[y : y + h, x : x + w]
                    else:
                        face_roi = frame

                    if face_roi is None or face_roi.size == 0:
                        return None
                    face_aligned = cv2.resize(face_roi, (112, 112))

                feature = self.recognizer.feature(face_aligned)  # Vector (1, 128)

            vec = feature.flatten().astype(np.float32)

            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm

            return vec.tolist()

        except Exception as exc:
            print(f"[BiometricExtractor] Error: {exc}")
            return None

    def compare(self, vec_a: List[float], vec_b: List[float]) -> Tuple[bool, float]:
        """
        Compara dos embeddings y devuelve (es_misma_persona, puntuacion_coseno).
        """
        a = np.array(vec_a, dtype=np.float32).reshape(1, -1)
        b = np.array(vec_b, dtype=np.float32).reshape(1, -1)
        with self._lock:
            score = float(self.recognizer.match(a, b, cv2.FaceRecognizerSF_FR_COSINE))
        return (score >= self.cosine_threshold), score