import customtkinter as ctk

class AdminView(ctk.CTkFrame):
    def __init__(self, parent, controller=None):
        super().__init__(parent, corner_radius=10)
        self.controller = controller

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Título
        self.title_label = ctk.CTkLabel(
            self, 
            text="Panel de Administración - Reporte de Tiempos", 
            font=ctk.CTkFont(size=20, weight="bold")
        )
        self.title_label.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="w")

        # Contenedor principal dinámico (cambia entre Login y Panel de Datos)
        self.content_container = ctk.CTkFrame(self, fg_color="transparent")
        self.content_container.grid(row=1, column=0, padx=20, pady=10, sticky="nsew")
        self.content_container.grid_columnconfigure(0, weight=1)
        self.content_container.grid_rowconfigure(0, weight=1)

        self.show_login_screen()

    def show_login_screen(self):
        """Muestra el formulario de acceso tipo admin."""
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
        """Contraseña simulada de administrador."""
        pwd = self.entry_pass.get()
        if pwd == "1234":  # Puedes cambiar la contraseña aquí
            self.show_dashboard()
        else:
            self.lbl_error.configure(text="❌ Contraseña incorrecta")

    def show_dashboard(self):
        """Muestra la tabla con el tiempo dedicado por usuario basado en entradas/salidas."""
        for widget in self.content_container.winfo_children():
            widget.destroy()

        # Marco de estadísticas y tiempos
        dash_frame = ctk.CTkFrame(self.content_container, fg_color="transparent")
        dash_frame.pack(fill="both", expand=True)

        lbl_info = ctk.CTkLabel(
            dash_frame, 
            text="Tiempo Total Dedicado por Usuario (Calculado por Check-In/Out)", 
            font=ctk.CTkFont(size=14, weight="bold")
        )
        lbl_info.pack(anchor="w", pady=(0, 10))

        # Lista deslizable con los reportes
        scroll_report = ctk.CTkScrollableFrame(dash_frame, fg_color="#1E293B", corner_radius=8)
        scroll_report.pack(fill="both", expand=True, pady=5)

        # Datos de ejemplo (aquí se conectarán los datos reales de la BD relacional)
        report_data = [
            ("Jorge Mejía Sosa", "Alumno", "Proyecto Biometría", "14 hrs 30 min"),
            ("Ana Gómez", "Becario", "Monitoreo de Agua", "22 hrs 15 min"),
            ("Carlos Ruiz", "Practicante", "Automatización PLC", "09 hrs 45 min"),
        ]

        # Cabecera de la tabla
        header_box = ctk.CTkFrame(scroll_report, fg_color="#334155")
        header_box.pack(fill="x", pady=2)
        ctk.CTkLabel(header_box, text="Usuario", font=ctk.CTkFont(weight="bold"), width=150, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Rol", font=ctk.CTkFont(weight="bold"), width=100, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Proyecto Asignado", font=ctk.CTkFont(weight="bold"), width=180, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Tiempo Acumulado", font=ctk.CTkFont(weight="bold"), width=130, anchor="w").pack(side="left", padx=10)

        # Filas de datos
        for user, role, project, time_spent in report_data:
            row = ctk.CTkFrame(scroll_report, fg_color="transparent")
            row.pack(fill="x", pady=2)
            ctk.CTkLabel(row, text=user, width=150, anchor="w").pack(side="left", padx=10)
            ctk.CTkLabel(row, text=role, width=100, anchor="w", text_color="gray").pack(side="left", padx=10)
            ctk.CTkLabel(row, text=project, width=180, anchor="w").pack(side="left", padx=10)
            ctk.CTkLabel(row, text=time_spent, width=130, anchor="w", text_color="#3B82F6", font=ctk.CTkFont(weight="bold")).pack(side="left", padx=10)