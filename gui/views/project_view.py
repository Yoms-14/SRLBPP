import customtkinter as ctk
from database_module import crear_proyecto, obtener_proyectos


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
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        self.title_label.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="w")

        # Formulario
        self.form_frame = ctk.CTkFrame(self, corner_radius=8)
        self.form_frame.grid(row=1, column=0, padx=20, pady=10, sticky="ew")

        self.lbl_proj_name = ctk.CTkLabel(
            self.form_frame, text="Nombre del Proyecto:", font=ctk.CTkFont(size=14, weight="bold")
        )
        self.lbl_proj_name.pack(anchor="w", padx=20, pady=(20, 5))

        self.entry_proj_name = ctk.CTkEntry(
            self.form_frame, placeholder_text="Ej. Monitoreo de Agua Jalisco", width=380
        )
        self.entry_proj_name.pack(anchor="w", padx=20, pady=(0, 15))
        self.entry_proj_name.bind("<Return>", lambda _: self.save_project())

        self.btn_save = ctk.CTkButton(
            self.form_frame,
            text="Guardar Proyecto",
            command=self.save_project,
            fg_color="#1f538d",
            height=38,
        )
        self.btn_save.pack(anchor="w", padx=20, pady=(0, 15))

        self.lbl_status = ctk.CTkLabel(self.form_frame, text="", text_color="#2fa572")
        self.lbl_status.pack(anchor="w", padx=20, pady=(0, 15))

        # Lista de proyectos registrados
        list_frame = ctk.CTkFrame(self, corner_radius=8)
        list_frame.grid(row=2, column=0, padx=20, pady=(5, 20), sticky="nsew")
        list_frame.grid_columnconfigure(0, weight=1)
        list_frame.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            list_frame,
            text="📂 Proyectos Activos en el Laboratorio",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).grid(row=0, column=0, padx=20, pady=(15, 10), sticky="w")

        self.scroll_projects = ctk.CTkScrollableFrame(list_frame, fg_color="#1E293B")
        self.scroll_projects.grid(row=1, column=0, padx=20, pady=(0, 15), sticky="nsew")

        self.refresh_projects_list()

    def save_project(self):
        name = self.entry_proj_name.get().strip()
        if not name:
            self.lbl_status.configure(
                text="⚠️ El nombre del proyecto es obligatorio.", text_color="orange"
            )
            return

        res = crear_proyecto(name)
        if res["ok"]:
            self.lbl_status.configure(text=f"✅ {res['mensaje']}", text_color="#2fa572")
            self.entry_proj_name.delete(0, "end")
            self.refresh_projects_list()
        else:
            self.lbl_status.configure(text=f"❌ {res['mensaje']}", text_color="red")

    def refresh_projects_list(self):
        for widget in self.scroll_projects.winfo_children():
            widget.destroy()

        res = obtener_proyectos()
        proyectos = res.get("proyectos", [])

        if not proyectos:
            ctk.CTkLabel(
                self.scroll_projects, text="Aún no hay proyectos registrados.", text_color="gray"
            ).pack(pady=20)
            return

        for p in proyectos:
            row = ctk.CTkFrame(self.scroll_projects, fg_color="#0F172A", corner_radius=6)
            row.pack(fill="x", pady=4, padx=4)
            ctk.CTkLabel(
                row, text=f"• {p['nombre']}", font=ctk.CTkFont(size=13, weight="bold")
            ).pack(anchor="w", padx=12, pady=8)