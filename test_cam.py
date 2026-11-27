import cv2
from src.vision.camera import CameraCapture
from src.vision.pose_validator import FacePoseValidator

validator = FacePoseValidator()

with CameraCapture(0) as cam:
    print("Presiona 'q' en la ventana de video para salir.")
    while True:
        frame = cam.read_frame()
        if frame is None:
            continue

        result = validator.validate(frame)
        
        color = (0, 255, 0) if result.is_valid else (0, 0, 255)
        text = f"Pose: {result.pose_name} ({result.confidence:.2f})"
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        cv2.imshow("Prueba SRLBPP - Vision", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cv2.destroyAllWindows()