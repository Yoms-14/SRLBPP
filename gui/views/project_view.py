import customtkinter as ctk

class ProjectView(ctk.CTkFrame):
    def __init__(self, parent, controller=None):
        super().__init__(parent, corner_radius=10)
        self.controller = controller

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        # Título
        self.title_label = ctk.CTkLabel(
            self, 
            text="Gestión de Proyectos", 
            font=ctk.CTkFont(size=20, weight="bold")
        )
        self.title_label.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="w")

        # Formulario simplificado (Solo Nombre del Proyecto)
        self.form_frame = ctk.CTkFrame(self, corner_radius=8)
        self.form_frame.grid(row=1, column=0, padx=20, pady=10, sticky="ew")

        self.lbl_proj_name = ctk.CTkLabel(self.form_frame, text="Nombre del Proyecto:", font=ctk.CTkFont(size=14, weight="bold"))
        self.lbl_proj_name.pack(anchor="w", padx=20, pady=(20, 5))

        self.entry_proj_name = ctk.CTkEntry(self.form_frame, placeholder_text="Ej. Monitoreo de Agua Jalisco", width=350)
        self.entry_proj_name.pack(anchor="w", padx=20, pady=(0, 15))

        self.btn_save = ctk.CTkButton(
            self.form_frame, 
            text="Guardar Proyecto", 
            command=self.save_project,
            fg_color="#1f538d",
            height=38
        )
        self.btn_save.pack(anchor="w", padx=20, pady=(0, 20))

        # Mensaje de estado
        self.lbl_status = ctk.CTkLabel(self.form_frame, text="", text_color="#2fa572")
        self.lbl_status.pack(anchor="w", padx=20, pady=(0, 15))

    def save_project(self):
        name = self.entry_proj_name.get().strip()

        if not name:
            self.lbl_status.configure(text="⚠️ El nombre del proyecto es obligatorio.", text_color="orange")
            return

        self.lbl_status.configure(text=f"✅ Proyecto '{name}' registrado exitosamente.", text_color="#2fa572")
        self.entry_proj_name.delete(0, 'end')