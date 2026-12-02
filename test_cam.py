import cv2
import numpy as np
from src.vision.camera import CameraCapture
from src.vision.pose_validator import FacePoseValidator
from src.vision.biometric_extractor import BiometricExtractor


def main():
    validator = FacePoseValidator()
    extractor = BiometricExtractor(cosine_threshold=0.40)
    registered_embedding = None

    print("=== SISTEMA SRLBPP INICIADO ===")
    print("Controles en la ventana de video:")
    print("  [ESPACIO]: Registrar tu rostro (toma 3 muestras frontales).")
    print("  [q]: Salir de la aplicacion.")

    with CameraCapture(0) as cam:
        while True:
            frame = cam.read_frame()
            if frame is None:
                continue

            result = validator.validate(frame)

            if result.face_bbox is not None:
                x, y, w, h = result.face_bbox
                box_color = (0, 255, 0) if result.is_valid else (0, 165, 255)
                cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)

            status_text = f"Alineate al frente (Actual: {result.pose_name})"
            status_color = (0, 0, 255)

            if result.is_valid and result.pose_name == "frente":
                embedding = extractor.extract_embedding(frame, result.face_bbox)

                if embedding is not None:
                    if registered_embedding is None:
                        status_text = "Rostro listo. Presiona [ESPACIO] para registrarte."
                        status_color = (0, 255, 255)
                    else:
                        is_match, score = extractor.compare(registered_embedding, embedding)
                        if is_match:
                            status_text = f"ACCESO PERMITIDO (Similitud: {score:.2f})"
                            status_color = (0, 255, 0)
                        else:
                            status_text = f"ACCESO DENEGADO (Similitud: {score:.2f})"
                            status_color = (0, 0, 255)

            cv2.putText(
                frame, f"Estado: {result.pose_name}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )
            cv2.putText(
                frame, status_text, (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2
            )

            cv2.imshow("SRLBPP - Vision y Biometria", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                if result.is_valid and result.pose_name == "frente":
                    muestras = []
                    for _ in range(3):
                        f = cam.read_frame()
                        if f is not None:
                            res = validator.validate(f)
                            if res.is_valid and res.face_bbox is not None:
                                emb = extractor.extract_embedding(f, res.face_bbox)
                                if emb is not None:
                                    muestras.append(np.array(emb, dtype=np.float32))
                        cv2.waitKey(100)

                    if muestras:
                        promedio = np.mean(muestras, axis=0)
                        promedio = promedio / np.linalg.norm(promedio)
                        registered_embedding = promedio.tolist()
                        print(f"[INFO] Rostro registrado con {len(muestras)} muestras (128 dims).")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()