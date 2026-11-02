import cv2
import numpy as np
from src.vision.pose_validator import FacePoseValidator
from src.vision.biometric_extractor import BiometricExtractor

def cosine_similarity(a, b):
    """Calcula la similitud de coseno entre dos vectores biométricos."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def main():
    cap = cv2.VideoCapture(0)
    validator = FacePoseValidator()
    extractor = BiometricExtractor(model_name="Facenet512")

    registered_embedding = None  # Plantilla de referencia para pruebas locales

    print("=== SISTEMA SRLBPP INICIADO ===")
    print("Controles en la ventana de video:")
    print("  [ESPACIO]: Registrar/Guardar tu rostro como referencia.")
    print("  [q]: Salir de la aplicación.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Validar postura facial
        result = validator.validate(frame)

        status_text = "Esperando postura frontal..."
        status_color = (0, 0, 255)
        similarity_score = 0.0

        # 2. Si la postura es válida y está de frente, procedemos a extraer el embedding
        if result.is_valid and result.pose_name == "frente":
            embedding = extractor.extract_embedding(frame)
            
            if embedding is not None:
                if registered_embedding is None:
                    status_text = "Rostro listo. Presiona [ESPACIO] para registrarte."
                    status_color = (0, 255, 255)
                else:
                    # Comparar con la referencia guardada localmente
                    similarity_score = cosine_similarity(np.array(embedding), np.array(registered_embedding))
                    if similarity_score > 0.65:  # Umbral típico de similitud
                        status_text = f"ACCESO PERMITIDO (Similitud: {similarity_score:.2f})"
                        status_color = (0, 255, 0)
                    else:
                        status_text = f"ACCESO DENEGADO (Similitud: {similarity_score:.2f})"
                        status_color = (0, 0, 255)
            else:
                status_text = "No se pudo extraer embedding"
        else:
            status_text = f"Alineate al frente (Actual: {result.pose_name})"

        # 3. Mostrar información en pantalla
        cv2.putText(frame, f"Pose: {result.pose_name} ({result.confidence:.2f})", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, status_text, (20, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

        cv2.imshow("SRLBPP - Prototipo de Vision y Biometria", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):  # Barra espaciadora para registrar plantilla de prueba
            if result.is_valid and result.pose_name == "frente":
                temp_emb = extractor.extract_embedding(frame)
                if temp_emb is not None:
                    registered_embedding = temp_emb
                    print("[INFO] ¡Rostro registrado localmente para pruebas!")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()