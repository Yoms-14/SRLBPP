import customtkinter as ctk
import cv2
from PIL import Image, ImageTk

class AccessView(ctk.CTkFrame):
    def __init__(self, parent, controller=None):
        super().__init__(parent, corner_radius=10)
        self.controller = controller

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Título de la vista
        self.title_label = ctk.CTkLabel(
            self, 
            text="Control de Acceso - Reconocimiento Facial", 
            font=ctk.CTkFont(size=20, weight="bold")
        )
        self.title_label.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="w")

        # Contenedor visual para la cámara
        self.camera_frame = ctk.CTkFrame(self, fg_color="#101010", corner_radius=8)
        self.camera_frame.grid(row=1, column=0, padx=20, pady=10, sticky="nsew")
        self.camera_frame.grid_columnconfigure(0, weight=1)
        self.camera_frame.grid_rowconfigure(0, weight=1)

        # Etiqueta donde se proyectará el video en tiempo real
        self.video_label = ctk.CTkLabel(self.camera_frame, text="")
        self.video_label.grid(row=0, column=0, sticky="nsew")

        # Inicializar la cámara web
        self.cap = cv2.VideoCapture(0)
        
        # Variable para controlar el bucle de video
        self.after_id = None

        # Iniciar el flujo de video
        self.update_video_feed()

    def update_video_feed(self):
        """Captura fotogramas de la cámara y los actualiza en la interfaz gráfica."""
        if self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # --- AQUÍ PUEDES INTEGRAR EL MÓDULO DE VISIÓN DE TU COMPAÑERO ---
                # Ejemplo: frame = tu_funcion_de_vision(frame)

                # Convertir de BGR (OpenCV) a RGB (PIL)
                cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(cv2image)
                
                # Crear imagen compatible con CustomTkinter
                imgtk = ctk.CTkImage(light_image=img, dark_image=img, size=(640, 480))
                
                self.video_label.configure(image=imgtk)
                self.video_label.image = imgtk  # Referencia para evitar que el recolector de basura elimine la imagen

            # Volver a ejecutar cada 15 ms para mantener fluidez
            self.after_id = self.after(15, self.update_video_feed)

    def destroy(self):
        """Libera la cámara y detiene el bucle de video al cerrar o cambiar de vista."""
        if self.after_id:
            self.after_cancel(self.after_id)
        if self.cap.isOpened():
            self.cap.release()
        super().destroy()