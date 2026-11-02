import customtkinter as ctk
from datetime import datetime

class AdminView(ctk.CTkFrame):
    def __init__(self, parent, controller=None):
        super().__init__(parent, corner_radius=10)
        self.controller = controller

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Título principal
        self.title_label = ctk.CTkLabel(
            self, 
            text="Panel de Administración - Control Total", 
            font=ctk.CTkFont(size=20, weight="bold")
        )
        self.title_label.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="w")

        # Contenedor dinámico principal
        self.content_container = ctk.CTkFrame(self, fg_color="transparent")
        self.content_container.grid(row=1, column=0, padx=20, pady=10, sticky="nsew")
        self.content_container.grid_columnconfigure(0, weight=1)
        self.content_container.grid_rowconfigure(0, weight=1)

        self.show_login_screen()

    def show_login_screen(self):
        """Pantalla de acceso protegido por contraseña."""
        for widget in self.content_container.winfo_children():
            widget.destroy()

        login_box = ctk.CTkFrame(self.content_container, corner_radius=10)
        login_box.place(relx=0.5, rely=0.4, anchor="center")

        lbl_lock = ctk.CTkLabel(login_box, text="🔒 Área Restringida", font=ctk.CTkFont(size=16, weight="bold"))
        lbl_lock.pack(padx=30, pady=(20, 10))

        self.entry_pass = ctk.CTkEntry(login_box, placeholder_text="Contraseña de Admin", show="*", width=250)
        self.entry_pass.pack(padx=30, pady=10)

        btn_login = ctk.CTkButton(login_box, text="Ingresar al Panel", command=self.verify_password, width=250)
        btn_login.pack(padx=30, pady=(10, 20))

        self.lbl_error = ctk.CTkLabel(login_box, text="", text_color="red")
        self.lbl_error.pack(padx=30, pady=(0, 15))

    def verify_password(self):
        pwd = self.entry_pass.get()
        if pwd == "1234":  # Contraseña predeterminada
            self.show_dashboard_main()
        else:
            self.lbl_error.configure(text="❌ Contraseña incorrecta")

    def show_dashboard_main(self):
        """Carga el panel con pestañas internas para Reportes y Gestión de Usuarios."""
        for widget in self.content_container.winfo_children():
            widget.destroy()

        self.content_container.grid_rowconfigure(1, weight=1)
        self.content_container.grid_columnconfigure(0, weight=1)

        # --- BARRA DE NAVEGACIÓN INTERNA ---
        nav_tabs = ctk.CTkFrame(self.content_container, fg_color="transparent")
        nav_tabs.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        self.btn_reports = ctk.CTkButton(nav_tabs, text="📊 Reporte de Tiempos y Filtros", command=self.load_reports_tab, width=220)
        self.btn_reports.pack(side="left", padx=(0, 10))

        self.btn_users = ctk.CTkButton(nav_tabs, text="👥 Gestión de Usuarios", command=self.load_users_tab, width=200, fg_color="#334155", hover_color="#1E293B")
        self.btn_users.pack(side="left")

        # Sub-contenedor para las vistas
        self.sub_content = ctk.CTkFrame(self.content_container, fg_color="transparent")
        self.sub_content.grid(row=1, column=0, sticky="nsew")
        self.sub_content.grid_columnconfigure(0, weight=1)
        self.sub_content.grid_rowconfigure(0, weight=1)

        # Cargar vista por defecto (Reportes)
        self.load_reports_tab()

    def load_reports_tab(self):
        """Pestaña 1: Reporte de tiempos con filtros de fecha (Punto 4)."""
        for widget in self.sub_content.winfo_children():
            widget.destroy()

        self.btn_reports.configure(fg_color="#1f538d")
        self.btn_users.configure(fg_color="#334155")

        frame = ctk.CTkFrame(self.sub_content, fg_color="transparent")
        frame.pack(fill="both", expand=True)
        frame.grid_rowconfigure(2, weight=1)
        frame.grid_columnconfigure(0, weight=1)

        # --- BARRA DE FILTROS DE FECHA ---
        filter_bar = ctk.CTkFrame(frame, corner_radius=8)
        filter_bar.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        ctk.CTkLabel(filter_bar, text="Desde:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(15, 5), pady=10)
        self.entry_date_start = ctk.CTkEntry(filter_bar, placeholder_text="YYYY-MM-DD", width=120)
        self.entry_date_start.insert(0, datetime.now().strftime("%Y-%m-01"))
        self.entry_date_start.pack(side="left", padx=5, pady=10)

        ctk.CTkLabel(filter_bar, text="Hasta:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(15, 5), pady=10)
        self.entry_date_end = ctk.CTkEntry(filter_bar, placeholder_text="YYYY-MM-DD", width=120)
        self.entry_date_end.insert(0, datetime.now().strftime("%Y-%m-%d"))
        self.entry_date_end.pack(side="left", padx=5, pady=10)

        btn_filter = ctk.CTkButton(filter_bar, text="Filtrar Rango", command=self.apply_date_filter, width=120, fg_color="#1f538d")
        btn_filter.pack(side="left", padx=(20, 15), pady=10)

        self.lbl_filter_status = ctk.CTkLabel(filter_bar, text="", text_color="#3B82F6")
        self.lbl_filter_status.pack(side="left", padx=10)

        # Título de tabla
        lbl_info = ctk.CTkLabel(
            frame, 
            text="Tiempo Total Dedicado por Usuario (Calculado por Check-In/Out)", 
            font=ctk.CTkFont(size=14, weight="bold")
        )
        lbl_info.grid(row=1, column=0, sticky="w", pady=(5, 5))

        # Tabla deslizable
        self.scroll_report = ctk.CTkScrollableFrame(frame, fg_color="#1E293B", corner_radius=8)
        self.scroll_report.grid(row=2, column=0, sticky="nsew", pady=5)

        self.populate_report_table()

    def populate_report_table(self):
        for widget in self.scroll_report.winfo_children():
            widget.destroy()

        report_data = [
            ("Jorge Mejía Sosa", "Alumno", "Proyecto Biometría", "14 hrs 30 min"),
            ("Ana Gómez", "Becario", "Monitoreo de Agua", "22 hrs 15 min"),
            ("Carlos Ruiz", "Practicante", "Automatización PLC", "09 hrs 45 min"),
        ]

        header_box = ctk.CTkFrame(self.scroll_report, fg_color="#334155")
        header_box.pack(fill="x", pady=2)
        ctk.CTkLabel(header_box, text="Usuario", font=ctk.CTkFont(weight="bold"), width=150, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Rol", font=ctk.CTkFont(weight="bold"), width=100, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Proyecto Asignado", font=ctk.CTkFont(weight="bold"), width=180, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Tiempo Acumulado", font=ctk.CTkFont(weight="bold"), width=130, anchor="w").pack(side="left", padx=10)

        for user, role, project, time_spent in report_data:
            row = ctk.CTkFrame(self.scroll_report, fg_color="transparent")
            row.pack(fill="x", pady=2)
            ctk.CTkLabel(row, text=user, width=150, anchor="w").pack(side="left", padx=10)
            ctk.CTkLabel(row, text=role, width=100, anchor="w", text_color="gray").pack(side="left", padx=10)
            ctk.CTkLabel(row, text=project, width=180, anchor="w").pack(side="left", padx=10)
            ctk.CTkLabel(row, text=time_spent, width=130, anchor="w", text_color="#3B82F6", font=ctk.CTkFont(weight="bold")).pack(side="left", padx=10)

    def apply_date_filter(self):
        start = self.entry_date_start.get().strip()
        end = self.entry_date_end.get().strip()
        self.lbl_filter_status.configure(text=f"✅ Mostrando registros del {start} al {end}")

    def load_users_tab(self):
        """Pestaña 2: Gestión y Edición de Usuarios Registrados (Punto 3)."""
        for widget in self.sub_content.winfo_children():
            widget.destroy()

        self.btn_users.configure(fg_color="#1f538d")
        self.btn_reports.configure(fg_color="#334155")

        frame = ctk.CTkFrame(self.sub_content, fg_color="transparent")
        frame.pack(fill="both", expand=True)
        frame.grid_rowconfigure(1, weight=1)
        frame.grid_columnconfigure(0, weight=1)

        lbl_info = ctk.CTkLabel(
            frame, 
            text="Administración de Usuarios (Modificar Roles o Dar de Baja)", 
            font=ctk.CTkFont(size=14, weight="bold")
        )
        lbl_info.grid(row=0, column=0, sticky="w", pady=(0, 10))

        scroll_users = ctk.CTkScrollableFrame(frame, fg_color="#1E293B", corner_radius=8)
        scroll_users.grid(row=1, column=0, sticky="nsew", pady=5)

        users_list = [
            ("Jorge Mejía Sosa", "Alumno"),
            ("Ana Gómez", "Becario"),
            ("Carlos Ruiz", "Practicante"),
            ("María Fernández", "Maestro")
        ]

        header_box = ctk.CTkFrame(scroll_users, fg_color="#334155")
        header_box.pack(fill="x", pady=2)
        ctk.CTkLabel(header_box, text="Nombre Completo", font=ctk.CTkFont(weight="bold"), width=220, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Rol en Laboratorio", font=ctk.CTkFont(weight="bold"), width=160, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Acciones", font=ctk.CTkFont(weight="bold"), width=180, anchor="center").pack(side="left", padx=10)

        for user, role in users_list:
            row = ctk.CTkFrame(scroll_users, fg_color="transparent")
            row.pack(fill="x", pady=5)
            
            ctk.CTkLabel(row, text=user, width=220, anchor="w").pack(side="left", padx=10)
            
            # Selector de cambio de rol
            combo_role = ctk.CTkOptionMenu(row, values=["Alumno", "Maestro", "Becario", "Practicante", "Prestador de servicio"], width=150)
            combo_role.set(role)
            combo_role.pack(side="left", padx=10)

            # Botón de eliminar / dar de baja
            btn_delete = ctk.CTkButton(
                row, 
                text="Eliminar", 
                fg_color="#B91C1C", 
                hover_color="#991B1B", 
                width=90,
                command=lambda u=user: self.delete_user_action(u)
            )
            btn_delete.pack(side="left", padx=10)

    def delete_user_action(self, username):
        print(f"Usuario eliminado del sistema: {username}")