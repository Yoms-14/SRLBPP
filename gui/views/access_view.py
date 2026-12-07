import threading
import time
import customtkinter as ctk
import cv2
from PIL import Image

from src.vision.camera import CameraCapture, DEFAULT_CAMERA_SOURCE
from src.vision.pose_validator import FacePoseValidator
from src.vision.biometric_extractor import BiometricExtractor
from database_module import TipoAcceso, registrar_acceso, obtener_registros_del_dia

SCAN_TIMEOUT_SECONDS = 15.0


class AccessView(ctk.CTkFrame):
    def __init__(self, parent, controller=None):
        super().__init__(parent, corner_radius=10)
        self.controller = controller
        self._destroyed = False

        self.camera = CameraCapture()
        self.validator = (
            controller.validator
            if controller is not None and hasattr(controller, "validator")
            else FacePoseValidator(min_confidence=0.75)
        )
        self.extractor = (
            controller.extractor
            if controller is not None and hasattr(controller, "extractor")
            else BiometricExtractor(cosine_threshold=0.55)
        )

        self.after_id = None
        self.is_scanning = False
        self.is_verifying = False
        self.pending_access_type = None
        self.scan_deadline = 0.0
        self._blank_image = ctk.CTkImage(
            light_image=Image.new("RGBA", (1, 1), (0, 0, 0, 0)),
            dark_image=Image.new("RGBA", (1, 1), (0, 0, 0, 0)),
            size=(1, 1),
        )

        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(1, weight=1)

        # --- TÍTULO Y BARRA DE CONFIGURACIÓN DE CÁMARA ---
        top_bar = ctk.CTkFrame(self, fg_color="transparent")
        top_bar.grid(row=0, column=0, columnspan=2, padx=20, pady=(15, 5), sticky="ew")

        self.title_label = ctk.CTkLabel(
            top_bar,
            text="Control de Acceso - Reconocimiento Facial",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        self.title_label.pack(side="left")

        cam_controls = ctk.CTkFrame(top_bar, fg_color="transparent")
        cam_controls.pack(side="right")

        ctk.CTkLabel(cam_controls, text="Cámara / URL:", font=ctk.CTkFont(size=12)).pack(
            side="left", padx=(0, 5)
        )
        self.entry_cam_source = ctk.CTkEntry(cam_controls, width=230)
        initial_source = (
            controller.camera_source
            if controller is not None and hasattr(controller, "camera_source")
            else str(DEFAULT_CAMERA_SOURCE)
        )
        self.entry_cam_source.insert(0, initial_source)
        self.entry_cam_source.pack(side="left", padx=5)

        self.btn_save_cam = ctk.CTkButton(
            cam_controls, text="Guardar", width=85, command=self.save_camera_source
        )
        self.btn_save_cam.pack(side="left", padx=(5, 0))

        # ==========================================
        # COLUMNA IZQUIERDA: CÁMARA Y BOTONES
        # ==========================================
        left_panel = ctk.CTkFrame(self, fg_color="transparent")
        left_panel.grid(row=1, column=0, padx=(20, 10), pady=10, sticky="nsew")
        left_panel.grid_rowconfigure(0, weight=1)
        left_panel.grid_columnconfigure(0, weight=1)

        self.camera_frame = ctk.CTkFrame(left_panel, fg_color="#101010", corner_radius=8)
        self.camera_frame.grid(row=0, column=0, sticky="nsew")
        self.camera_frame.grid_columnconfigure(0, weight=1)
        self.camera_frame.grid_rowconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(
            self.camera_frame,
            image=self._blank_image,
            text="[ Cámara apagada ]\n\nPresiona 'Registrar ENTRADA' o 'Registrar SALIDA'\npara encender la cámara y escanear tu rostro.",
            font=ctk.CTkFont(size=14),
            text_color="gray",
        )
        self.video_label.grid(row=0, column=0, sticky="nsew")

        # Controles de Entrada / Salida / Cancelar
        controls_frame = ctk.CTkFrame(left_panel, fg_color="transparent")
        controls_frame.grid(row=1, column=0, pady=(12, 5), sticky="ew")
        controls_frame.grid_columnconfigure((0, 1), weight=1)

        self.btn_entrada = ctk.CTkButton(
            controls_frame,
            text="🟢 Registrar ENTRADA",
            height=45,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#15803d",
            hover_color="#166534",
            command=lambda: self.start_access_scan(TipoAcceso.ENTRADA),
        )
        self.btn_entrada.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        self.btn_salida = ctk.CTkButton(
            controls_frame,
            text="🟠 Registrar SALIDA",
            height=45,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#c2410c",
            hover_color="#9a3412",
            command=lambda: self.start_access_scan(TipoAcceso.SALIDA),
        )
        self.btn_salida.grid(row=0, column=1, padx=(6, 0), sticky="ew")

        self.btn_cancel = ctk.CTkButton(
            controls_frame,
            text="✖ Cancelar",
            height=45,
            width=100,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#475569",
            hover_color="#334155",
            command=self.cancel_access_scan,
        )

        self.lbl_feedback = ctk.CTkLabel(
            left_panel,
            text="Presiona Entrada o Salida para iniciar el reconocimiento.",
            font=ctk.CTkFont(size=14, weight="bold"),
            wraplength=520,
        )
        self.lbl_feedback.grid(row=2, column=0, pady=(8, 5))

        # ==========================================
        # COLUMNA DERECHA: BITÁCORA DEL DÍA
        # ==========================================
        right_panel = ctk.CTkFrame(self, corner_radius=8)
        right_panel.grid(row=1, column=1, padx=(10, 20), pady=10, sticky="nsew")
        right_panel.grid_rowconfigure(1, weight=1)
        right_panel.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            right_panel,
            text="📋 Registros de Hoy",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).grid(row=0, column=0, padx=15, pady=(15, 10), sticky="w")

        self.scroll_logs = ctk.CTkScrollableFrame(right_panel, fg_color="#1E293B")
        self.scroll_logs.grid(row=1, column=0, padx=15, pady=(0, 15), sticky="nsew")

        self.refresh_daily_logs()

    def save_camera_source(self):
        source = self.entry_cam_source.get().strip()
        if self.controller is not None:
            self.controller.camera_source = source
        self.lbl_feedback.configure(
            text=f"✅ Fuente de cámara guardada: {source}", text_color="#3B82F6"
        )

    def _set_idle_camera_view(self, message: str | None = None, color: str = "gray"):
        texto = message or (
            "[ Cámara apagada ]\n\n"
            "Presiona 'Registrar ENTRADA' o 'Registrar SALIDA'\n"
            "para encender la cámara y escanear tu rostro."
        )
        self.video_label.configure(image=self._blank_image, text=texto, text_color=color)
        self.video_label.image = self._blank_image

    def _stop_scanning(self, idle_message: str | None = None, idle_color: str = "gray"):
        self.is_scanning = False
        self.is_verifying = False
        self.pending_access_type = None
        if self.after_id:
            self.after_cancel(self.after_id)
            self.after_id = None
        self.camera.release()

        self.btn_cancel.grid_forget()
        self.btn_entrada.configure(state="normal")
        self.btn_salida.configure(state="normal")
        self._set_idle_camera_view(idle_message, idle_color)

    def cancel_access_scan(self):
        if not self.is_scanning:
            return
        self._stop_scanning()
        self.lbl_feedback.configure(text="Escaneo cancelado.", text_color="gray")

    def start_access_scan(self, tipo_acceso: TipoAcceso):
        if self.is_scanning:
            return

        source = self.entry_cam_source.get().strip()
        if self.controller is not None:
            self.controller.camera_source = source

        self.btn_entrada.configure(state="disabled")
        self.btn_salida.configure(state="disabled")
        self._set_idle_camera_view("⏳ Encendiendo cámara...", "#3B82F6")
        self.lbl_feedback.configure(
            text=f"⏳ Iniciando cámara para registrar {tipo_acceso.value}...",
            text_color="#3B82F6",
        )
        self.update_idletasks()

        self.camera.set_source(source)
        if not self.camera.open():
            self.btn_entrada.configure(state="normal")
            self.btn_salida.configure(state="normal")
            self._set_idle_camera_view(
                f"❌ No se pudo conectar a:\n{source}\n\nVerifica la IP de DroidCam o prueba con 0 o 1.",
                "orange",
            )
            self.lbl_feedback.configure(
                text="❌ Error de conexión con la cámara.", text_color="red"
            )
            return

        self.pending_access_type = tipo_acceso
        self.is_scanning = True
        self.is_verifying = False
        self.scan_deadline = time.time() + SCAN_TIMEOUT_SECONDS
        self.btn_cancel.grid(row=0, column=2, padx=(6, 0), sticky="ew")
        self.lbl_feedback.configure(
            text=f"📷 Escaneando rostro para {tipo_acceso.value}... Mira de frente a la cámara.",
            text_color="#3B82F6",
        )
        self._scan_video_loop()

    def _scan_video_loop(self):
        if not self.is_scanning or self._destroyed:
            return

        restante = self.scan_deadline - time.time()
        if restante <= 0:
            self._stop_scanning()
            self.lbl_feedback.configure(
                text="⌛ Tiempo de espera agotado sin detectar un rostro compatible.",
                text_color="orange",
            )
            return

        frame = self.camera.read_frame()
        if frame is not None:
            frame = cv2.flip(frame, 1)
            display_frame = frame.copy()

            result = self.validator.validate(frame)

            if result.face_bbox is not None:
                x, y, w, h = result.face_bbox
                color = (0, 255, 0) if result.is_valid else (0, 165, 255)
                label_txt = (
                    "Analizando identidad..."
                    if result.is_valid
                    else f"Ajusta posicion ({result.pose_name})"
                )
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    display_frame,
                    label_txt,
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

            cv2.putText(
                display_frame,
                f"Escaneando {self.pending_access_type.value} ({int(restante)}s)",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            cv2image = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(cv2image)
            imgtk = ctk.CTkImage(light_image=img, dark_image=img, size=(520, 390))

            self.video_label.configure(image=imgtk, text="")
            self.video_label.image = imgtk

            if result.is_valid and result.face_bbox is not None and not self.is_verifying:
                self.is_verifying = True
                frame_snapshot = frame.copy()
                bbox_snapshot = result.face_bbox
                landmarks_snapshot = (
                    result.face_landmarks.copy()
                    if result.face_landmarks is not None
                    else None
                )
                tipo_snapshot = self.pending_access_type
                threading.Thread(
                    target=self._worker_verify_and_log,
                    args=(frame_snapshot, bbox_snapshot, landmarks_snapshot, tipo_snapshot),
                    daemon=True,
                ).start()

        self.after_id = self.after(25, self._scan_video_loop)

    def _worker_verify_and_log(
        self, frame_bgr, face_bbox, face_landmarks, tipo_acceso: TipoAcceso
    ):
        embedding = self.extractor.extract_embedding(
            frame_bgr, face_bbox=face_bbox, face_landmarks=face_landmarks
        )
        if embedding is None:
            if not self._destroyed:
                self.after(0, self._on_verify_step_result, {"codigo": "RETRY"})
            return

        resultado = registrar_acceso(embedding=embedding, tipo_acceso=tipo_acceso)
        if not self._destroyed:
            self.after(0, self._on_verify_step_result, resultado)

    def _on_verify_step_result(self, resultado: dict):
        if self._destroyed or not self.is_scanning:
            return

        self.is_verifying = False

        if resultado.get("ok"):
            self._stop_scanning(
                idle_message=f"✅ {resultado['mensaje']}\n\n[ Cámara apagada ]",
                idle_color="#2fa572",
            )
            self.lbl_feedback.configure(text=f"✅ {resultado['mensaje']}", text_color="#2fa572")
            self.refresh_daily_logs()
            return

        codigo = resultado.get("codigo", "")
        if codigo in ("ROSTRO_NO_RECONOCIDO", "RETRY"):
            # Sigue escaneando automáticamente hasta que detecte un rostro compatible
            sim = resultado.get("similitud")
            detalle_sim = f" (similitud: {sim:.2f})" if isinstance(sim, (int, float)) else ""
            self.lbl_feedback.configure(
                text=f"🔍 Buscando rostro compatible{detalle_sim}... Mira de frente a la cámara.",
                text_color="#3B82F6",
            )
        else:
            # Error de negocio (ej. Entrada/Salida duplicada o Salida sin Entrada): detener escaneo
            self._stop_scanning()
            self.lbl_feedback.configure(text=f"❌ {resultado.get('mensaje', 'Error')}", text_color="red")

    def refresh_daily_logs(self):
        for widget in self.scroll_logs.winfo_children():
            widget.destroy()

        res = obtener_registros_del_dia(mas_recientes_primero=True)
        registros = res.get("registros", [])

        if not registros:
            ctk.CTkLabel(
                self.scroll_logs, text="Sin movimientos registrados hoy.", text_color="gray"
            ).pack(pady=20)
            return

        for reg in registros:
            card = ctk.CTkFrame(self.scroll_logs, fg_color="#0F172A", corner_radius=6)
            card.pack(fill="x", pady=4, padx=4)

            badge_color = "#2fa572" if reg["tipo"] == "Entrada" else "#f97316"
            ctk.CTkLabel(
                card,
                text=f"{reg['hora']} • {reg['tipo']}",
                font=ctk.CTkFont(size=12, weight="bold"),
                text_color=badge_color,
            ).pack(anchor="w", padx=10, pady=(6, 0))

            ctk.CTkLabel(
                card,
                text=f"{reg['nombre_completo']} ({reg['rol']})",
                font=ctk.CTkFont(size=13),
            ).pack(anchor="w", padx=10, pady=(0, 6))

    def destroy(self):
        self._destroyed = True
        self.is_scanning = False
        if self.after_id:
            self.after_cancel(self.after_id)
        self.camera.release()
        super().destroy()