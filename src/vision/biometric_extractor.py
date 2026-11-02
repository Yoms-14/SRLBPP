import os
import tempfile
from typing import Optional, List
import cv2
from deepface import DeepFace

class BiometricExtractor:
    def __init__(self, model_name: str = "Facenet512"):
        self.model_name = model_name

    def extract_embedding(self, frame) -> Optional[List[float]]:
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                temp_path = tmp.name

            cv2.imwrite(temp_path, frame)
            
            results = DeepFace.represent(
                img_path=temp_path,
                model_name=self.model_name,
                enforce_detection=False,
                detector_backend="opencv"
            )

            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

            if results and isinstance(results, list) and len(results) > 0:
                return results[0].get("embedding")
            return None

        except Exception as exc:
            print(f"[BiometricExtractor] Error: {exc}")
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
            return None