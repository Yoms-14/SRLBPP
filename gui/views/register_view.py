import customtkinter as ctk

class RegisterView(ctk.CTkFrame):
    def __init__(self, parent, controller=None):
        super().__init__(parent, corner_radius=10)
        self.controller = controller

        # Configuración de retícula (Grid)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # --- TÍTULO DE LA VISTA ---
        self.title_label = ctk.CTkLabel(
            self, 
            text="Registro de Nuevo Usuario (Alta Biométrica)", 
            font=ctk.CTkFont(size=20, weight="bold")
        )
        self.title_label.grid(row=0, column=0, columnspan=2, padx=20, pady=(20, 10), sticky="w")

        # ==========================================
        # COLUMNA IZQUIERDA: FORMULARIO DE DATOS
        # ==========================================
        self.form_frame = ctk.CTkFrame(self, corner_radius=8)
        self.form_frame.grid(row=1, column=0, padx=(20, 10), pady=10, sticky="nsew")

        # Campo: Nombre Completo
        self.lbl_name = ctk.CTkLabel(self.form_frame, text="Nombre Completo:", font=ctk.CTkFont(size=14, weight="bold"))
        self.lbl_name.pack(anchor="w", padx=20, pady=(20, 5))
        
        self.entry_name = ctk.CTkEntry(self.form_frame, placeholder_text="Ej. Jorge Mejía Sosa", width=300)
        self.entry_name.pack(anchor="w", padx=20, pady=(0, 15))

        # Campo: Rol en el Laboratorio
        self.lbl_role = ctk.CTkLabel(self.form_frame, text="Rol en el Laboratorio:", font=ctk.CTkFont(size=14, weight="bold"))
        self.lbl_role.pack(anchor="w", padx=20, pady=(10, 5))

        self.roles_list = ["Alumno", "Maestro", "Becario", "Practicante", "Prestador de servicio"]
        self.combo_role = ctk.CTkOptionMenu(self.form_frame, values=self.roles_list, width=300)
        self.combo_role.set("Alumno")
        self.combo_role.pack(anchor="w", padx=20, pady=(0, 20))

        # --- ESTADO DE CAPTURA DE LOS 5 ÁNGULOS ---
        self.lbl_angles = ctk.CTkLabel(self.form_frame, text="Progreso de Captura Facial:", font=ctk.CTkFont(size=14, weight="bold"))
        self.lbl_angles.pack(anchor="w", padx=20, pady=(10, 5))

        self.angles_frame = ctk.CTkFrame(self.form_frame, fg_color="transparent")
        self.angles_frame.pack(fill="x", padx=20, pady=5)

        # Diccionario para controlar las etiquetas de cada ángulo
        self.angle_labels = {}
        angles = [
            ("front", "1. Frente"),
            ("left", "2. Izquierda"),
            ("right", "3. Derecha"),
            ("up", "4. Arriba"),
            ("down", "5. Abajo")
        ]

        for key, text in angles:
            lbl = ctk.CTkLabel(
                self.angles_frame, 
                text=f"⏳ {text}", 
                font=ctk.CTkFont(size=13),
                text_color="gray"
            )
            lbl.pack(anchor="w", pady=2)
            self.angle_labels[key] = lbl

        # Botón para iniciar captura
        self.btn_start_capture = ctk.CTkButton(
            self.form_frame, 
            text="Iniciar Captura Facial", 
            command=self.start_capture_process,
            fg_color="#1f538d",
            hover_color="#14375e",
            height=40
        )
        self.btn_start_capture.pack(anchor="w", padx=20, pady=(30, 20))

        # ==========================================
        # COLUMNA DERECHA: CANVA DE LA CÁMARA
        # ==========================================
        self.camera_frame = ctk.CTkFrame(self, corner_radius=8, fg_color="#101010")
        self.camera_frame.grid(row=1, column=1, padx=(10, 20), pady=10, sticky="nsew")

        # Etiqueta donde Dev 1/Dev 3 renderizarán el frame de OpenCV
        self.video_label = ctk.CTkLabel(
            self.camera_frame, 
            text="[ Vista Previa de Cámara ]\n\nPresione 'Iniciar Captura Facial' para activar", 
            font=ctk.CTkFont(size=14),
            text_color="gray"
        )
        self.video_label.pack(expand=True, fill="both", padx=10, pady=10)

    def start_capture_process(self):
        """Función que se ejecutará al dar clic en iniciar captura."""
        name = self.entry_name.get().strip()
        role = self.combo_role.get()

        if not name:
            # Mostrar alerta si no ha ingresado el nombre
            self.video_label.configure(text="⚠️ Por favor ingrese el Nombre Completo antes de iniciar.", text_color="orange")
            return

        self.video_label.configure(text=f"Iniciando cámara para: {name} ({role})...\nPor favor mire de frente a la cámara.", text_color="white")
        
        # Aquí se conectará más adelante la llamada al Módulo 1 (vision)

    def update_angle_status(self, angle_key, completed=True):
        """
        Permite actualizar visualmente cuando el Módulo de Visión detecta un ángulo.
        Ejemplo: update_angle_status('front', True)
        """
        if angle_key in self.angle_labels:
            if completed:
                current_text = self.angle_labels[angle_key].cget("text").replace("⏳", "✅")
                self.angle_labels[angle_key].configure(text=current_text, text_color="#2fa572")
            else:
                current_text = self.angle_labels[angle_key].cget("text").replace("✅", "⏳")
                self.angle_labels[angle_key].configure(text=current_text, text_color="gray")
                