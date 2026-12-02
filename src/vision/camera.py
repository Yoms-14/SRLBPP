import cv2
from typing import Optional, Union

# Puedes poner la URL de DroidCam (ej. "http://192.168.1.33:4747/video") o un índice (0, 1, 2)
DEFAULT_CAMERA_SOURCE: Union[int, str] = "http://192.168.1.33:4747/video"


class CameraCapture:
    def __init__(self, camera_source: Union[int, str] = DEFAULT_CAMERA_SOURCE):
        self.camera_source = camera_source
        self.cap = None

    def set_source(self, source: Union[int, str]):
        """Permite cambiar el índice o URL de la cámara en caliente."""
        texto = str(source).strip()
        if texto.isdigit():
            self.camera_source = int(texto)
        else:
            self.camera_source = texto

    def open(self) -> bool:
        self.release()
        print(f"[CameraCapture] Intentando abrir fuente: {self.camera_source}")

        if isinstance(self.camera_source, int):
            self.cap = cv2.VideoCapture(self.camera_source, cv2.CAP_MSMF)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(self.camera_source)
        else:
            # Flujo MJPEG / HTTP (DroidCam o IP Webcam)
            self.cap = cv2.VideoCapture(self.camera_source)

        if self.cap is not None and self.cap.isOpened():
            ok, frame = self.cap.read()
            if ok and frame is not None:
                print(f"[CameraCapture] Conectado con éxito a: {self.camera_source}")
                return True
            self.release()

        print(f"[CameraCapture] Falló la conexión con: {self.camera_source}")
        return False

    def read_frame(self) -> Optional[object]:
        if self.cap is None or not self.cap.isOpened():
            return None
        ok, frame = self.cap.read()
        if not ok:
            return None
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()