import time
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

    def _try_open_capture(self, source: Union[int, str], backend: Optional[int] = None) -> bool:
        """Intenta abrir una fuente con un backend específico y valida con lecturas iniciales."""
        self.release()
        try:
            if backend is not None:
                self.cap = cv2.VideoCapture(source, backend)
            else:
                self.cap = cv2.VideoCapture(source)
        except Exception as exc:
            print(f"[CameraCapture] Excepción con backend {backend}: {exc}")
            self.release()
            return False

        if self.cap is None or not self.cap.isOpened():
            self.release()
            return False

        # Reducir búfer interno para evitar retraso en video en vivo
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        # Lecturas de calentamiento: los flujos MJPEG de DroidCam suelen tardar 1-3 intentos
        for _ in range(5):
            ok, frame = self.cap.read()
            if ok and frame is not None and frame.size > 0:
                return True
            time.sleep(0.08)

        self.release()
        return False

    def open(self) -> bool:
        self.release()
        print(f"[CameraCapture] Intentando abrir fuente: {self.camera_source}")

        if isinstance(self.camera_source, int):
            # Probar DSHOW (ideal para cámaras virtuales como DroidCam), MSMF y backend por defecto
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, None]
            for backend in backends:
                if self._try_open_capture(self.camera_source, backend):
                    print(f"[CameraCapture] Conectado a índice {self.camera_source} (backend={backend})")
                    return True
        else:
            # En Windows, OpenCV suele fallar con streams HTTP MJPEG si usa MSMF; FFMPEG los abre directo
            urls_a_probar = [self.camera_source]
            if self.camera_source.endswith("/video"):
                base = self.camera_source[: -len("/video")]
                urls_a_probar.append(f"{base}/mjpegfeed?640x480")

            for url in urls_a_probar:
                for backend in (cv2.CAP_FFMPEG, None):
                    if self._try_open_capture(url, backend):
                        print(f"[CameraCapture] Conectado con éxito a: {url} (backend={backend})")
                        return True

        print(f"[CameraCapture] Falló la conexión con: {self.camera_source}")
        return False

    def read_frame(self) -> Optional[object]:
        if self.cap is None or not self.cap.isOpened():
            return None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        return frame

    def release(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()