import threading
import customtkinter as ctk
import cv2
from PIL import Image

from src.vision.camera import CameraCapture, DEFAULT_CAMERA_SOURCE
from src.vision.pose_validator import FacePoseValidator
from src.vision.biometric_extractor import BiometricExtractor
from database_module import TipoAcceso, registrar_acceso, obtener_registros_del_dia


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
            else BiometricExtractor(cosine_threshold=0.40)
        )

        self.after_id = None
        self.is_processing = False
        self.latest_frame = None
        self.latest_bbox = None
        self.face_detected = False

        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(1, weight=1)

        # --- TÍTULO Y BARRA DE CONEXIÓN DE CÁMARA ---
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

        self.btn_connect_cam = ctk.CTkButton(
            cam_controls, text="Conectar", width=85, command=self.reconnect_camera
        )
        self.btn_connect_cam.pack(side="left", padx=(5, 0))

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
            text="Conectando cámara...",
            font=ctk.CTkFont(size=14),
            text_color="gray",
        )
        self.video_label.grid(row=0, column=0, sticky="nsew")

        # Controles de Entrada / Salida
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
            command=lambda: self.trigger_access(TipoAcceso.ENTRADA),
        )
        self.btn_entrada.grid(row=0, column=0, padx=(0, 8), sticky="ew")

        self.btn_salida = ctk.CTkButton(
            controls_frame,
            text="🟠 Registrar SALIDA",
            height=45,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#c2410c",
            hover_color="#9a3412",
            command=lambda: self.trigger_access(TipoAcceso.SALIDA),
        )
        self.btn_salida.grid(row=0, column=1, padx=(8, 0), sticky="ew")

        self.lbl_feedback = ctk.CTkLabel(
            left_panel,
            text="Colócate frente a la cámara y presiona Entrada o Salida.",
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
        self.reconnect_camera()
        self.update_video_feed()

    def reconnect_camera(self):
        source = self.entry_cam_source.get().strip()
        if self.controller is not None:
            self.controller.camera_source = source
        self.camera.set_source(source)
        if self.camera.open():
            self.video_label.configure(text="")
        else:
            self.video_label.configure(
                image=None,
                text=f"❌ No se pudo conectar a:\n{source}\n\nVerifica la IP de DroidCam o prueba con 0 o 1.",
                text_color="orange",
            )
            self.video_label.image = None

    def update_video_feed(self):
        if self._destroyed:
            return

        frame = self.camera.read_frame()
        if frame is not None:
            frame = cv2.flip(frame, 1)
            self.latest_frame = frame.copy()
            display_frame = frame.copy()

            result = self.validator.validate(frame)
            self.face_detected = result.face_bbox is not None and result.is_valid
            self.latest_bbox = result.face_bbox

            if result.face_bbox is not None:
                x, y, w, h = result.face_bbox
                color = (0, 255, 0) if result.is_valid else (0, 165, 255)
                label_txt = (
                    f"Rostro listo ({result.pose_name})"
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

            cv2image = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(cv2image)
            imgtk = ctk.CTkImage(light_image=img, dark_image=img, size=(520, 390))

            self.video_label.configure(image=imgtk, text="")
            self.video_label.image = imgtk

        self.after_id = self.after(20, self.update_video_feed)

    def trigger_access(self, tipo_acceso: TipoAcceso):
        if self.is_processing:
            return

        if self.latest_frame is None or self.latest_bbox is None or not self.face_detected:
            self.lbl_feedback.configure(
                text="⚠️ No se detecta un rostro válido frente a la cámara. Acércate y céntrate.",
                text_color="orange",
            )
            return

        self.is_processing = True
        self.btn_entrada.configure(state="disabled")
        self.btn_salida.configure(state="disabled")
        self.lbl_feedback.configure(
            text="⏳ Verificando identidad facial...", text_color="#3B82F6"
        )

        frame_snapshot = self.latest_frame.copy()
        bbox_snapshot = self.latest_bbox
        threading.Thread(
            target=self._worker_verify_and_log,
            args=(frame_snapshot, bbox_snapshot, tipo_acceso),
            daemon=True,
        ).start()

    def _worker_verify_and_log(self, frame_bgr, face_bbox, tipo_acceso: TipoAcceso):
        embedding = self.extractor.extract_embedding(frame_bgr, face_bbox=face_bbox)
        if embedding is None:
            if not self._destroyed:
                self.after(
                    0,
                    self._on_access_result,
                    {"ok": False, "mensaje": "No se pudo procesar el rostro. Intenta de nuevo."},
                )
            return

        resultado = registrar_acceso(embedding=embedding, tipo_acceso=tipo_acceso)
        if not self._destroyed:
            self.after(0, self._on_access_result, resultado)

    def _on_access_result(self, resultado: dict):
        if self._destroyed:
            return
        self.is_processing = False
        self.btn_entrada.configure(state="normal")
        self.btn_salida.configure(state="normal")

        if resultado.get("ok"):
            self.lbl_feedback.configure(text=f"✅ {resultado['mensaje']}", text_color="#2fa572")
            self.refresh_daily_logs()
        else:
            self.lbl_feedback.configure(text=f"❌ {resultado['mensaje']}", text_color="red")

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
        if self.after_id:
            self.after_cancel(self.after_id)
        self.camera.release()
        super().destroy()