import customtkinter as ctk
from database_module import verificar_consistencia, reset_servicio
from src.vision.camera import DEFAULT_CAMERA_SOURCE
from src.vision.pose_validator import FacePoseValidator
from src.vision.biometric_extractor import BiometricExtractor
from gui.views.register_view import RegisterView
from gui.views.access_view import AccessView
from gui.views.project_view import ProjectView
from gui.views.admin_view import AdminView

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class MainApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Sistema de Control de Acceso - Laboratorio")
        self.geometry("1150x680")
        self.minsize(980, 580)

        # Auditoría inicial de SQLite <-> ChromaDB al arrancar
        verificar_consistencia(reparar=True)

        # Recursos compartidos de Visión y Biometría (se cargan una sola vez)
        self.camera_source = str(DEFAULT_CAMERA_SOURCE)
        self.validator = FacePoseValidator(min_confidence=0.75)
        self.extractor = BiometricExtractor(cosine_threshold=0.40)

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- PANEL LATERAL ---
        self.sidebar_frame = ctk.CTkFrame(self, width=220, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(5, weight=1)

        self.logo_label = ctk.CTkLabel(
            self.sidebar_frame,
            text="LAB CONTROL",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 15))

        self.btn_access = ctk.CTkButton(
            self.sidebar_frame, text="🕒 Checador / Acceso", command=self.show_access_view
        )
        self.btn_access.grid(row=1, column=0, padx=20, pady=8)

        self.btn_register = ctk.CTkButton(
            self.sidebar_frame, text="👤 Registrar Usuario", command=self.show_register_view
        )
        self.btn_register.grid(row=2, column=0, padx=20, pady=8)

        self.btn_projects = ctk.CTkButton(
            self.sidebar_frame, text="📂 Agregar Proyecto", command=self.show_project_view
        )
        self.btn_projects.grid(row=3, column=0, padx=20, pady=8)

        self.btn_admin = ctk.CTkButton(
            self.sidebar_frame,
            text="📊 Panel Admin / Tiempos",
            command=self.show_admin_view,
            fg_color="#B91C1C",
            hover_color="#991B1B",
        )
        self.btn_admin.grid(row=4, column=0, padx=20, pady=8)

        # Área Principal
        self.main_content = ctk.CTkFrame(self, corner_radius=10)
        self.main_content.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        self.main_content.grid_columnconfigure(0, weight=1)
        self.main_content.grid_rowconfigure(0, weight=1)

        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        # Vista inicial por defecto
        self.show_access_view()

    def clear_main_content(self):
        for widget in self.main_content.winfo_children():
            widget.destroy()

    def show_access_view(self):
        self.clear_main_content()
        AccessView(self.main_content, controller=self).pack(fill="both", expand=True)

    def show_register_view(self):
        self.clear_main_content()
        RegisterView(self.main_content, controller=self).pack(fill="both", expand=True)

    def show_project_view(self):
        self.clear_main_content()
        ProjectView(self.main_content, controller=self).pack(fill="both", expand=True)

    def show_admin_view(self):
        self.clear_main_content()
        AdminView(self.main_content, controller=self).pack(fill="both", expand=True)

    def on_closing(self):
        self.clear_main_content()
        reset_servicio()
        self.destroy()