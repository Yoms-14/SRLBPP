import threading
import customtkinter as ctk
import cv2
from PIL import Image

from src.vision.camera import CameraCapture, DEFAULT_CAMERA_SOURCE
from src.vision.pose_validator import FacePoseValidator
from src.vision.biometric_extractor import BiometricExtractor
from database_module import (
    RolUsuario,
    PoseFacial,
    obtener_proyectos,
    obtener_usuarios,
    registrar_nuevo_usuario,
)

REQUIRED_STABLE_FRAMES = 8


class RegisterView(ctk.CTkFrame):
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

        self.is_capturing = False
        self.is_saving = False
        self.after_id = None
        self.captured_frames = {}  # {PoseFacial: (frame_bgr, face_bbox, face_landmarks)}
        self.stable_frames_count = 0

        self.pose_sequence = [
            (PoseFacial.FRENTE, "1. Frente (mira al centro)"),
            (PoseFacial.IZQUIERDA, "2. Izquierda (gira rostro a la izq.)"),
            (PoseFacial.DERECHA, "3. Derecha (gira rostro a la der.)"),
        ]

        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # --- TÍTULO Y CAMPO DE CÁMARA ---
        top_bar = ctk.CTkFrame(self, fg_color="transparent")
        top_bar.grid(row=0, column=0, columnspan=2, padx=20, pady=(15, 5), sticky="ew")

        self.title_label = ctk.CTkLabel(
            top_bar,
            text="Registro de Nuevo Usuario (Alta Biométrica)",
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

        # --- COLUMNA IZQUIERDA: FORMULARIO ---
        self.form_frame = ctk.CTkFrame(self, corner_radius=8)
        self.form_frame.grid(row=1, column=0, padx=(20, 10), pady=10, sticky="nsew")

        self.lbl_name = ctk.CTkLabel(
            self.form_frame, text="Nombre Completo:", font=ctk.CTkFont(size=14, weight="bold")
        )
        self.lbl_name.pack(anchor="w", padx=20, pady=(15, 5))

        self.entry_name = ctk.CTkEntry(
            self.form_frame, placeholder_text="Ej. Jorge Mejía Sosa", width=300
        )
        self.entry_name.pack(anchor="w", padx=20, pady=(0, 10))

        self.lbl_role = ctk.CTkLabel(
            self.form_frame,
            text="Rol en el Laboratorio:",
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self.lbl_role.pack(anchor="w", padx=20, pady=(5, 5))

        self.roles_list = RolUsuario.valores()
        self.combo_role = ctk.CTkOptionMenu(self.form_frame, values=self.roles_list, width=300)
        self.combo_role.set(RolUsuario.ALUMNO.value)
        self.combo_role.pack(anchor="w", padx=20, pady=(0, 10))

        self.lbl_project = ctk.CTkLabel(
            self.form_frame, text="Proyecto Asignado:", font=ctk.CTkFont(size=14, weight="bold")
        )
        self.lbl_project.pack(anchor="w", padx=20, pady=(5, 5))

        self.proyectos_map = {"Sin asignar": None}
        res_proy = obtener_proyectos()
        for p in res_proy.get("proyectos", []):
            self.proyectos_map[p["nombre"]] = p["id"]

        self.combo_project = ctk.CTkOptionMenu(
            self.form_frame, values=list(self.proyectos_map.keys()), width=300
        )
        self.combo_project.set("Sin asignar")
        self.combo_project.pack(anchor="w", padx=20, pady=(0, 10))

        # --- ESTADO DE CAPTURA DE LOS 3 ÁNGULOS ---
        self.lbl_angles = ctk.CTkLabel(
            self.form_frame,
            text="Progreso de Captura Facial:",
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self.lbl_angles.pack(anchor="w", padx=20, pady=(8, 5))

        self.angles_frame = ctk.CTkFrame(self.form_frame, fg_color="transparent")
        self.angles_frame.pack(fill="x", padx=20, pady=5)

        self.angle_labels = {}
        for pose_enum, text in self.pose_sequence:
            lbl = ctk.CTkLabel(
                self.angles_frame,
                text=f"⏳ {text}",
                font=ctk.CTkFont(size=13),
                text_color="gray",
            )
            lbl.pack(anchor="w", pady=2)
            self.angle_labels[pose_enum] = lbl

        self.btn_start_capture = ctk.CTkButton(
            self.form_frame,
            text="Iniciar Captura Facial",
            command=self.start_capture_process,
            fg_color="#1f538d",
            hover_color="#14375e",
            height=40,
        )
        self.btn_start_capture.pack(anchor="w", padx=20, pady=(20, 8))

        self.lbl_status = ctk.CTkLabel(
            self.form_frame, text="", font=ctk.CTkFont(size=13, weight="bold"), wraplength=320
        )
        self.lbl_status.pack(anchor="w", padx=20, pady=(5, 10))

        # --- COLUMNA DERECHA: CÁMARA ---
        self.camera_frame = ctk.CTkFrame(self, corner_radius=8, fg_color="#101010")
        self.camera_frame.grid(row=1, column=1, padx=(10, 20), pady=10, sticky="nsew")

        self.video_label = ctk.CTkLabel(
            self.camera_frame,
            text="[ Vista Previa de Cámara ]\n\nPresione 'Iniciar Captura Facial' para activar",
            font=ctk.CTkFont(size=14),
            text_color="gray",
        )
        self.video_label.pack(expand=True, fill="both", padx=10, pady=10)

    def _get_next_pending_pose(self):
        for pose_enum, label_text in self.pose_sequence:
            if pose_enum not in self.captured_frames:
                return pose_enum, label_text
        return None, None

    def start_capture_process(self):
        if self.is_saving:
            return

        name = " ".join(self.entry_name.get().split())
        if not name:
            self.lbl_status.configure(
                text="⚠️ Por favor ingrese el Nombre Completo antes de iniciar.",
                text_color="orange",
            )
            return

        usuarios_existentes = obtener_usuarios().get("usuarios", [])
        if any(u["nombre_completo"].casefold() == name.casefold() for u in usuarios_existentes):
            self.lbl_status.configure(
                text=f"❌ El usuario '{name}' ya está registrado en el sistema.",
                text_color="red",
            )
            return

        self.captured_frames.clear()
        self.stable_frames_count = 0
        for pose_enum, text in self.pose_sequence:
            self.angle_labels[pose_enum].configure(text=f"⏳ {text}", text_color="gray")

        source = self.entry_cam_source.get().strip()
        if self.controller is not None:
            self.controller.camera_source = source
        self.camera.set_source(source)
        if not self.camera.open():
            self.lbl_status.configure(
                text=f"❌ No se pudo abrir la cámara ({source}).", text_color="red"
            )
            return

        self.is_capturing = True
        self.btn_start_capture.configure(state="disabled", text="Capturando poses...")
        self.lbl_status.configure(
            text="Coloca tu rostro dentro del recuadro y sigue las instrucciones.",
            text_color="#3B82F6",
        )
        self._update_camera_loop()

    def _update_camera_loop(self):
        if not self.is_capturing or self._destroyed:
            return

        frame = self.camera.read_frame()
        if frame is not None:
            frame = cv2.flip(frame, 1)
            display_frame = frame.copy()

            target_pose, _ = self._get_next_pending_pose()

            if target_pose is not None:
                result = self.validator.validate(frame)
                pose_matched = (
                    result.is_valid
                    and result.face_bbox is not None
                    and result.pose_name == target_pose.value
                )

                color = (0, 255, 0) if pose_matched else (0, 165, 255)
                if result.face_bbox is not None:
                    x, y, w, h = result.face_bbox
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)

                if pose_matched:
                    self.stable_frames_count += 1
                    progress = f" ({self.stable_frames_count}/{REQUIRED_STABLE_FRAMES})"
                    if self.stable_frames_count >= REQUIRED_STABLE_FRAMES:
                        landmarks_copy = (
                            result.face_landmarks.copy()
                            if result.face_landmarks is not None
                            else None
                        )
                        self.captured_frames[target_pose] = (
                            frame.copy(),
                            result.face_bbox,
                            landmarks_copy,
                        )
                        self.update_angle_status(target_pose, True)
                        self.stable_frames_count = 0
                else:
                    self.stable_frames_count = 0
                    progress = ""

                cv2.putText(
                    display_frame,
                    f"Objetivo: {target_pose.value.upper()}{progress} | Actual: {result.pose_name}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    color,
                    2,
                )

            rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            imgtk = ctk.CTkImage(light_image=img, dark_image=img, size=(500, 380))
            self.video_label.configure(image=imgtk, text="")
            self.video_label.image = imgtk

            if len(self.captured_frames) == len(self.pose_sequence):
                self._finish_capture_and_save()
                return

        self.after_id = self.after(20, self._update_camera_loop)

    def _finish_capture_and_save(self):
        self.is_capturing = False
        self.is_saving = True
        self.camera.release()

        self.video_label.configure(
            image=None,
            text="⏳ Procesando biometría facial (SFace)...\nPor favor espere unos segundos.",
            text_color="#3B82F6",
        )
        self.video_label.image = None
        self.lbl_status.configure(text="Extrayendo vectores faciales...", text_color="#3B82F6")

        nombre = self.entry_name.get().strip()
        rol = self.combo_role.get()
        id_proyecto = self.proyectos_map.get(self.combo_project.get())
        frames_snapshot = dict(self.captured_frames)

        threading.Thread(
            target=self._worker_extract_and_register,
            args=(nombre, rol, id_proyecto, frames_snapshot),
            daemon=True,
        ).start()

    def _worker_extract_and_register(
        self, nombre: str, rol: str, id_proyecto: str | None, frames_dict: dict
    ):
        vectores = {}
        for pose_enum, (frame_bgr, face_bbox, face_landmarks) in frames_dict.items():
            emb = self.extractor.extract_embedding(
                frame_bgr, face_bbox=face_bbox, face_landmarks=face_landmarks
            )
            if emb is None:
                if not self._destroyed:
                    self.after(
                        0,
                        self._on_register_complete,
                        {
                            "ok": False,
                            "mensaje": (
                                f"No se pudo extraer el vector de la pose '{pose_enum.value}'. "
                                "Intenta de nuevo con mejor iluminación."
                            ),
                        },
                    )
                return
            vectores[pose_enum] = emb

        resultado = registrar_nuevo_usuario(
            nombre=nombre,
            rol=rol,
            embeddings=vectores,
            id_proyecto=id_proyecto,
        )
        if not self._destroyed:
            self.after(0, self._on_register_complete, resultado)

    def _on_register_complete(self, resultado: dict):
        if self._destroyed:
            return
        self.is_saving = False
        self.btn_start_capture.configure(state="normal", text="Iniciar Captura Facial")

        if resultado.get("ok"):
            self.lbl_status.configure(text=f"✅ {resultado['mensaje']}", text_color="#2fa572")
            self.video_label.configure(
                text="✅ ¡Registro Completado!\nEl usuario ya puede registrar su acceso.",
                text_color="#2fa572",
            )
            self.entry_name.delete(0, "end")
        else:
            self.lbl_status.configure(text=f"❌ {resultado['mensaje']}", text_color="red")
            self.video_label.configure(
                text="❌ Error en el registro.\nVerifique el mensaje e intente nuevamente.",
                text_color="red",
            )

    def update_angle_status(self, pose_enum, completed=True):
        if pose_enum in self.angle_labels:
            lbl = self.angle_labels[pose_enum]
            if completed:
                lbl.configure(text=lbl.cget("text").replace("⏳", "✅"), text_color="#2fa572")
            else:
                lbl.configure(text=lbl.cget("text").replace("✅", "⏳"), text_color="gray")

    def destroy(self):
        self._destroyed = True
        self.is_capturing = False
        if self.after_id:
            self.after_cancel(self.after_id)
        self.camera.release()
        super().destroy()