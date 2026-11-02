import customtkinter as ctk
from datetime import datetime

class AccessView(ctk.CTkFrame):
    def __init__(self, parent, controller=None):
        super().__init__(parent, corner_radius=10)
        self.controller = controller

        # Configuración de retícula (Grid)
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(1, weight=1)

        # --- TÍTULO Y HORA EN TIEMPO REAL ---
        self.header_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.header_frame.grid(row=0, column=0, columnspan=2, padx=20, pady=(15, 5), sticky="ew")

        self.title_label = ctk.CTkLabel(
            self.header_frame, 
            text="Control de Acceso Automático - Laboratorio", 
            font=ctk.CTkFont(size=20, weight="bold")
        )
        self.title_label.pack(side="left")

        self.clock_label = ctk.CTkLabel(
            self.header_frame, 
            text="", 
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color="#3B82F6"
        )
        self.clock_label.pack(side="right")
        self.update_clock()

        # ==========================================
        # COLUMNA IZQUIERDA: CÁMARA Y ESTADO
        # ==========================================
        self.camera_container = ctk.CTkFrame(self, corner_radius=8, fg_color="#101010")
        self.camera_container.grid(row=1, column=0, padx=(20, 10), pady=10, sticky="nsew")

        self.video_feed = ctk.CTkLabel(
            self.camera_container, 
            text="[ Buscando rostro... Manténgase frente a la cámara ]", 
            font=ctk.CTkFont(size=14),
            text_color="gray"
        )
        self.video_feed.pack(expand=True, fill="both", padx=10, pady=10)

        # ==========================================
        # COLUMNA DERECHA: TARJETA Y BITÁCORA
        # ==========================================
        self.info_container = ctk.CTkFrame(self, fg_color="transparent")
        self.info_container.grid(row=1, column=1, padx=(10, 20), pady=10, sticky="nsew")
        self.info_container.grid_rowconfigure(1, weight=1)
        self.info_container.grid_columnconfigure(0, weight=1)

        # --- TARJETA DE ACCESO DETECTADO ---
        self.card_access = ctk.CTkFrame(self.info_container, corner_radius=8, fg_color="#1E293B")
        self.card_access.grid(row=0, column=0, pady=(0, 10), sticky="ew")

        self.lbl_card_status = ctk.CTkLabel(
            self.card_access, 
            text="ESPERANDO DETECCIÓN", 
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="gray"
        )
        self.lbl_card_status.pack(padx=15, pady=(15, 5), anchor="w")

        self.lbl_user_name = ctk.CTkLabel(
            self.card_access, 
            text="---", 
            font=ctk.CTkFont(size=20, weight="bold")
        )
        self.lbl_user_name.pack(padx=15, pady=2, anchor="w")

        self.lbl_user_role = ctk.CTkLabel(
            self.card_access, 
            text="Rol: ---", 
            font=ctk.CTkFont(size=14),
            text_color="gray"
        )
        self.lbl_user_role.pack(padx=15, pady=(0, 15), anchor="w")

        # --- BITÁCORA ---
        self.log_frame = ctk.CTkFrame(self.info_container, corner_radius=8)
        self.log_frame.grid(row=1, column=0, sticky="nsew")

        self.lbl_log_title = ctk.CTkLabel(
            self.log_frame, 
            text="Últimos Accesos de Hoy", 
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.lbl_log_title.pack(padx=15, pady=(15, 10), anchor="w")

        self.scroll_logs = ctk.CTkScrollableFrame(self.log_frame, fg_color="transparent")
        self.scroll_logs.pack(fill="both", expand=True, padx=10, pady=(0, 10))

    def update_clock(self):
        now = datetime.now().strftime("%d/%m/%Y - %H:%M:%S")
        self.clock_label.configure(text=now)
        self.after(1000, self.update_clock)