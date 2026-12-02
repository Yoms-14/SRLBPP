from typing import Optional, List
import numpy as np
from deepface import DeepFace


class BiometricExtractor:
    def __init__(self, model_name: str = "Facenet512"):
        self.model_name = model_name

    def extract_embedding(self, frame: np.ndarray) -> Optional[List[float]]:
        """
        Extrae el vector biométrico directamente desde el arreglo numpy (BGR)
        sin escribir archivos temporales en disco.
        """
        try:
            results = DeepFace.represent(
                img_path=frame,
                model_name=self.model_name,
                enforce_detection=False,
                detector_backend="opencv",
            )

            if results and isinstance(results, list) and len(results) > 0:
                return results[0].get("embedding")
            return None

        except Exception as exc:
            print(f"[BiometricExtractor] Error al extraer embedding: {exc}")
            return None