import customtkinter as ctk
from datetime import datetime
from sqlalchemy import select

from database_module import (
    RolUsuario,
    asignar_proyecto_usuario,
    crear_proyecto,
    eliminar_proyecto,
    eliminar_usuario,
    obtener_proyectos,
    obtener_registros_del_dia,
    obtener_reporte_tiempos,
)
from database_module.relational_db import get_database
from database_module.models import Usuario


class AdminView(ctk.CTkFrame):
    def __init__(self, parent, controller=None):
        super().__init__(parent, corner_radius=10)
        self.controller = controller

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self.title_label = ctk.CTkLabel(
            self,
            text="Panel de Administración - Control Total",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        self.title_label.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="w")

        self.content_container = ctk.CTkFrame(self, fg_color="transparent")
        self.content_container.grid(row=1, column=0, padx=20, pady=10, sticky="nsew")
        self.content_container.grid_columnconfigure(0, weight=1)
        self.content_container.grid_rowconfigure(0, weight=1)

        self.show_login_screen()

    def show_login_screen(self):
        for widget in self.content_container.winfo_children():
            widget.destroy()

        login_box = ctk.CTkFrame(self.content_container, corner_radius=10)
        login_box.place(relx=0.5, rely=0.4, anchor="center")

        lbl_lock = ctk.CTkLabel(
            login_box, text="🔒 Área Restringida", font=ctk.CTkFont(size=16, weight="bold")
        )
        lbl_lock.pack(padx=30, pady=(20, 10))

        self.entry_pass = ctk.CTkEntry(
            login_box, placeholder_text="Contraseña de Admin", show="*", width=250
        )
        self.entry_pass.pack(padx=30, pady=10)
        self.entry_pass.bind("<Return>", lambda _: self.verify_password())

        btn_login = ctk.CTkButton(
            login_box, text="Ingresar al Panel", command=self.verify_password, width=250
        )
        btn_login.pack(padx=30, pady=(10, 20))

        self.lbl_error = ctk.CTkLabel(login_box, text="", text_color="red")
        self.lbl_error.pack(padx=30, pady=(0, 15))

    def verify_password(self):
        if self.entry_pass.get() == "1234":
            self.show_dashboard_main()
        else:
            self.lbl_error.configure(text="❌ Contraseña incorrecta")

    def show_dashboard_main(self):
        for widget in self.content_container.winfo_children():
            widget.destroy()

        self.content_container.grid_rowconfigure(1, weight=1)
        self.content_container.grid_columnconfigure(0, weight=1)

        nav_tabs = ctk.CTkFrame(self.content_container, fg_color="transparent")
        nav_tabs.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        self.btn_reports = ctk.CTkButton(
            nav_tabs,
            text="⏱️ Reporte de Tiempos",
            command=self.load_reports_tab,
            width=190,
        )
        self.btn_reports.pack(side="left", padx=(0, 10))

        self.btn_daily = ctk.CTkButton(
            nav_tabs,
            text="📋 Bitácora Diaria",
            command=self.load_daily_tab,
            width=170,
            fg_color="#334155",
            hover_color="#1E293B",
        )
        self.btn_daily.pack(side="left", padx=(0, 10))

        self.btn_users = ctk.CTkButton(
            nav_tabs,
            text="👥 Gestión de Usuarios",
            command=self.load_users_tab,
            width=190,
            fg_color="#334155",
            hover_color="#1E293B",
        )
        self.btn_users.pack(side="left", padx=(0, 10))

        self.btn_projects = ctk.CTkButton(
            nav_tabs,
            text="📂 Proyectos",
            command=self.load_projects_tab,
            width=160,
            fg_color="#334155",
            hover_color="#1E293B",
        )
        self.btn_projects.pack(side="left")

        self.sub_content = ctk.CTkFrame(self.content_container, fg_color="transparent")
        self.sub_content.grid(row=1, column=0, sticky="nsew")
        self.sub_content.grid_columnconfigure(0, weight=1)
        self.sub_content.grid_rowconfigure(0, weight=1)

        self.load_reports_tab()

    def _highlight_tab(self, active_btn):
        for btn in (self.btn_reports, self.btn_daily, self.btn_users, self.btn_projects):
            btn.configure(fg_color="#1f538d" if btn is active_btn else "#334155")

    # -----------------------------------------------------------------------
    # Pestaña 1: Reporte de Tiempos Acumulados por Rango de Fechas
    # -----------------------------------------------------------------------
    def load_reports_tab(self):
        for widget in self.sub_content.winfo_children():
            widget.destroy()

        self._highlight_tab(self.btn_reports)

        frame = ctk.CTkFrame(self.sub_content, fg_color="transparent")
        frame.pack(fill="both", expand=True)
        frame.grid_rowconfigure(1, weight=1)
        frame.grid_columnconfigure(0, weight=1)

        filter_bar = ctk.CTkFrame(frame, corner_radius=8)
        filter_bar.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        ctk.CTkLabel(
            filter_bar, text="Desde:", font=ctk.CTkFont(size=12, weight="bold")
        ).pack(side="left", padx=(15, 5), pady=10)
        self.entry_date_start = ctk.CTkEntry(filter_bar, width=120)
        self.entry_date_start.insert(0, datetime.now().strftime("%Y-%m-01"))
        self.entry_date_start.pack(side="left", padx=5, pady=10)

        ctk.CTkLabel(
            filter_bar, text="Hasta:", font=ctk.CTkFont(size=12, weight="bold")
        ).pack(side="left", padx=(15, 5), pady=10)
        self.entry_date_end = ctk.CTkEntry(filter_bar, width=120)
        self.entry_date_end.insert(0, datetime.now().strftime("%Y-%m-%d"))
        self.entry_date_end.pack(side="left", padx=5, pady=10)

        btn_filter = ctk.CTkButton(
            filter_bar,
            text="Calcular Tiempos",
            command=self.populate_time_report,
            width=140,
            fg_color="#1f538d",
        )
        btn_filter.pack(side="left", padx=(15, 15), pady=10)

        self.lbl_time_status = ctk.CTkLabel(filter_bar, text="", text_color="#3B82F6")
        self.lbl_time_status.pack(side="left", padx=10)

        self.scroll_time_report = ctk.CTkScrollableFrame(frame, fg_color="#1E293B", corner_radius=8)
        self.scroll_time_report.grid(row=1, column=0, sticky="nsew", pady=5)

        self.populate_time_report()

    def populate_time_report(self):
        for widget in self.scroll_time_report.winfo_children():
            widget.destroy()

        inicio = self.entry_date_start.get().strip()
        fin = self.entry_date_end.get().strip()
        res = obtener_reporte_tiempos(inicio, fin)

        if not res["ok"]:
            self.lbl_time_status.configure(text=f"⚠️ {res['mensaje']}", text_color="orange")
            return

        self.lbl_time_status.configure(text=f"✅ {res['mensaje']}", text_color="#3B82F6")

        header_box = ctk.CTkFrame(self.scroll_time_report, fg_color="#334155")
        header_box.pack(fill="x", pady=2)
        ctk.CTkLabel(header_box, text="Usuario", font=ctk.CTkFont(weight="bold"), width=190, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Rol", font=ctk.CTkFont(weight="bold"), width=130, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Proyecto", font=ctk.CTkFont(weight="bold"), width=180, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Sesiones", font=ctk.CTkFont(weight="bold"), width=80, anchor="center").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Tiempo Acumulado", font=ctk.CTkFont(weight="bold"), width=140, anchor="w").pack(side="left", padx=10)

        filas = res.get("reporte", [])
        if not filas:
            ctk.CTkLabel(self.scroll_time_report, text="No hay usuarios registrados.", text_color="gray").pack(pady=20)
            return

        for item in filas:
            row = ctk.CTkFrame(self.scroll_time_report, fg_color="transparent")
            row.pack(fill="x", pady=3)
            ctk.CTkLabel(row, text=item["nombre_completo"], width=190, anchor="w").pack(side="left", padx=10)
            ctk.CTkLabel(row, text=item["rol"], width=130, anchor="w", text_color="gray").pack(side="left", padx=10)
            ctk.CTkLabel(row, text=item["proyecto"], width=180, anchor="w").pack(side="left", padx=10)
            ctk.CTkLabel(row, text=str(item["sesiones_completas"]), width=80, anchor="center").pack(side="left", padx=10)
            ctk.CTkLabel(
                row,
                text=item["tiempo_formateado"],
                width=140,
                anchor="w",
                text_color="#3B82F6",
                font=ctk.CTkFont(weight="bold"),
            ).pack(side="left", padx=10)

    # -----------------------------------------------------------------------
    # Pestaña 2: Bitácora Diaria
    # -----------------------------------------------------------------------
    def load_daily_tab(self):
        for widget in self.sub_content.winfo_children():
            widget.destroy()

        self._highlight_tab(self.btn_daily)

        frame = ctk.CTkFrame(self.sub_content, fg_color="transparent")
        frame.pack(fill="both", expand=True)
        frame.grid_rowconfigure(1, weight=1)
        frame.grid_columnconfigure(0, weight=1)

        filter_bar = ctk.CTkFrame(frame, corner_radius=8)
        filter_bar.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        ctk.CTkLabel(
            filter_bar, text="Fecha (AAAA-MM-DD):", font=ctk.CTkFont(size=12, weight="bold")
        ).pack(side="left", padx=(15, 5), pady=10)

        self.entry_date = ctk.CTkEntry(filter_bar, width=130)
        self.entry_date.insert(0, datetime.now().strftime("%Y-%m-%d"))
        self.entry_date.pack(side="left", padx=5, pady=10)

        btn_filter = ctk.CTkButton(
            filter_bar,
            text="Consultar Día",
            command=self.populate_daily_table,
            width=130,
            fg_color="#1f538d",
        )
        btn_filter.pack(side="left", padx=(15, 15), pady=10)

        self.lbl_filter_status = ctk.CTkLabel(filter_bar, text="", text_color="#3B82F6")
        self.lbl_filter_status.pack(side="left", padx=10)

        self.scroll_report = ctk.CTkScrollableFrame(frame, fg_color="#1E293B", corner_radius=8)
        self.scroll_report.grid(row=1, column=0, sticky="nsew", pady=5)

        self.populate_daily_table()

    def populate_daily_table(self):
        for widget in self.scroll_report.winfo_children():
            widget.destroy()

        fecha_str = self.entry_date.get().strip()
        res = obtener_registros_del_dia(fecha_str)

        if not res["ok"]:
            self.lbl_filter_status.configure(text=f"⚠️ {res['mensaje']}", text_color="orange")
            return

        self.lbl_filter_status.configure(text=f"✅ {res['mensaje']}", text_color="#3B82F6")

        header_box = ctk.CTkFrame(self.scroll_report, fg_color="#334155")
        header_box.pack(fill="x", pady=2)
        ctk.CTkLabel(header_box, text="Hora", font=ctk.CTkFont(weight="bold"), width=110, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Movimiento", font=ctk.CTkFont(weight="bold"), width=110, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Usuario", font=ctk.CTkFont(weight="bold"), width=240, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Rol", font=ctk.CTkFont(weight="bold"), width=160, anchor="w").pack(side="left", padx=10)

        for reg in res["registros"]:
            row = ctk.CTkFrame(self.scroll_report, fg_color="transparent")
            row.pack(fill="x", pady=2)
            ctk.CTkLabel(row, text=reg["hora"], width=110, anchor="w").pack(side="left", padx=10)
            color_tipo = "#2fa572" if reg["tipo"] == "Entrada" else "#f97316"
            ctk.CTkLabel(row, text=reg["tipo"], width=110, anchor="w", text_color=color_tipo, font=ctk.CTkFont(weight="bold")).pack(side="left", padx=10)
            ctk.CTkLabel(row, text=reg["nombre_completo"], width=240, anchor="w").pack(side="left", padx=10)
            ctk.CTkLabel(row, text=reg["rol"], width=160, anchor="w", text_color="gray").pack(side="left", padx=10)

    # -----------------------------------------------------------------------
    # Pestaña 3: Gestión de Usuarios (Rol, Proyecto y Baja)
    # -----------------------------------------------------------------------
    def load_users_tab(self):
        for widget in self.sub_content.winfo_children():
            widget.destroy()

        self._highlight_tab(self.btn_users)

        frame = ctk.CTkFrame(self.sub_content, fg_color="transparent")
        frame.pack(fill="both", expand=True)
        frame.grid_rowconfigure(1, weight=1)
        frame.grid_columnconfigure(0, weight=1)

        self.lbl_users_status = ctk.CTkLabel(
            frame,
            text="Administración de Usuarios Registrados",
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self.lbl_users_status.grid(row=0, column=0, sticky="w", pady=(0, 10))

        self.scroll_users = ctk.CTkScrollableFrame(frame, fg_color="#1E293B", corner_radius=8)
        self.scroll_users.grid(row=1, column=0, sticky="nsew", pady=5)

        self.populate_users_table()

    def populate_users_table(self):
        for widget in self.scroll_users.winfo_children():
            widget.destroy()

        proyectos_map = {"Sin asignar": None}
        for p in obtener_proyectos().get("proyectos", []):
            proyectos_map[p["nombre"]] = p["id"]
        nombres_proyectos = list(proyectos_map.keys())

        db = get_database()
        with db.session_scope() as session:
            usuarios = session.scalars(select(Usuario).order_by(Usuario.nombre_completo)).all()
            lista_usuarios = [u.to_dict() for u in usuarios]

        header_box = ctk.CTkFrame(self.scroll_users, fg_color="#334155")
        header_box.pack(fill="x", pady=2)
        ctk.CTkLabel(header_box, text="Nombre Completo", font=ctk.CTkFont(weight="bold"), width=200, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Rol", font=ctk.CTkFont(weight="bold"), width=155, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Proyecto", font=ctk.CTkFont(weight="bold"), width=185, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(header_box, text="Acciones", font=ctk.CTkFont(weight="bold"), width=110, anchor="center").pack(side="left", padx=10)

        if not lista_usuarios:
            ctk.CTkLabel(self.scroll_users, text="No hay usuarios registrados.", text_color="gray").pack(pady=20)
            return

        for user in lista_usuarios:
            row = ctk.CTkFrame(self.scroll_users, fg_color="transparent")
            row.pack(fill="x", pady=4)

            ctk.CTkLabel(row, text=user["nombre_completo"], width=200, anchor="w").pack(side="left", padx=10)

            combo_role = ctk.CTkOptionMenu(row, values=RolUsuario.valores(), width=150)
            combo_role.set(user["rol"])
            combo_role.configure(
                command=lambda nuevo_rol, uid=user["id"]: self.update_user_role(uid, nuevo_rol)
            )
            combo_role.pack(side="left", padx=10)

            combo_proj = ctk.CTkOptionMenu(row, values=nombres_proyectos, width=180)
            combo_proj.set(user["proyecto"] if user["proyecto"] in proyectos_map else "Sin asignar")
            combo_proj.configure(
                command=lambda nombre_p, uid=user["id"], pmap=proyectos_map: self.update_user_project(
                    uid, pmap.get(nombre_p)
                )
            )
            combo_proj.pack(side="left", padx=10)

            btn_delete = ctk.CTkButton(
                row,
                text="Eliminar",
                fg_color="#B91C1C",
                hover_color="#991B1B",
                width=90,
                command=lambda uid=user["id"]: self.delete_user_action(uid),
            )
            btn_delete.pack(side="left", padx=10)

    def update_user_role(self, uid: str, nuevo_rol: str):
        db = get_database()
        with db.session_scope() as session:
            usuario = session.get(Usuario, uid)
            if usuario:
                usuario.rol = RolUsuario.desde_texto(nuevo_rol)
        self.lbl_users_status.configure(text="✅ Rol actualizado correctamente.", text_color="#2fa572")

    def update_user_project(self, uid: str, id_proyecto: str | None):
        res = asignar_proyecto_usuario(uid, id_proyecto)
        if res["ok"]:
            self.lbl_users_status.configure(text=f"✅ {res['mensaje']}", text_color="#2fa572")
        else:
            self.lbl_users_status.configure(text=f"❌ {res['mensaje']}", text_color="red")

    def delete_user_action(self, uid: str):
        res = eliminar_usuario(uid)
        if res["ok"]:
            self.lbl_users_status.configure(text=f"✅ {res['mensaje']}", text_color="#2fa572")
            self.populate_users_table()
        else:
            self.lbl_users_status.configure(text=f"❌ {res['mensaje']}", text_color="red")

    # -----------------------------------------------------------------------
    # Pestaña 4: Gestión de Proyectos (Crear y Eliminar)
    # -----------------------------------------------------------------------
    def load_projects_tab(self):
        for widget in self.sub_content.winfo_children():
            widget.destroy()

        self._highlight_tab(self.btn_projects)

        frame = ctk.CTkFrame(self.sub_content, fg_color="transparent")
        frame.pack(fill="both", expand=True)
        frame.grid_rowconfigure(1, weight=1)
        frame.grid_columnconfigure(0, weight=1)

        form_bar = ctk.CTkFrame(frame, corner_radius=8)
        form_bar.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        ctk.CTkLabel(
            form_bar,
            text="Nuevo Proyecto:",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(side="left", padx=(15, 8), pady=12)

        self.entry_proj_name = ctk.CTkEntry(
            form_bar,
            placeholder_text="Ej. Monitoreo de Agua Jalisco",
            width=320,
        )
        self.entry_proj_name.pack(side="left", padx=5, pady=12)
        self.entry_proj_name.bind("<Return>", lambda _: self.create_project_action())

        btn_create = ctk.CTkButton(
            form_bar,
            text="➕ Crear Proyecto",
            command=self.create_project_action,
            fg_color="#15803d",
            hover_color="#166534",
            width=150,
        )
        btn_create.pack(side="left", padx=(10, 15), pady=12)

        self.lbl_projects_status = ctk.CTkLabel(
            form_bar,
            text="",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.lbl_projects_status.pack(side="left", padx=5)

        self.scroll_projects = ctk.CTkScrollableFrame(
            frame, fg_color="#1E293B", corner_radius=8
        )
        self.scroll_projects.grid(row=1, column=0, sticky="nsew", pady=5)

        self.populate_projects_table()

    def create_project_action(self):
        nombre = self.entry_proj_name.get().strip()
        if not nombre:
            self.lbl_projects_status.configure(
                text="⚠️ Escribe el nombre del proyecto.", text_color="orange"
            )
            return

        res = crear_proyecto(nombre)
        if res["ok"]:
            self.lbl_projects_status.configure(
                text=f"✅ {res['mensaje']}", text_color="#2fa572"
            )
            self.entry_proj_name.delete(0, "end")
            self.populate_projects_table()
        else:
            self.lbl_projects_status.configure(
                text=f"❌ {res['mensaje']}", text_color="red"
            )

    def delete_project_action(self, id_proyecto: str):
        res = eliminar_proyecto(id_proyecto)
        if res["ok"]:
            self.lbl_projects_status.configure(
                text=f"✅ {res['mensaje']}", text_color="#2fa572"
            )
            self.populate_projects_table()
        else:
            self.lbl_projects_status.configure(
                text=f"❌ {res['mensaje']}", text_color="red"
            )

    def populate_projects_table(self):
        for widget in self.scroll_projects.winfo_children():
            widget.destroy()

        header_box = ctk.CTkFrame(self.scroll_projects, fg_color="#334155")
        header_box.pack(fill="x", pady=2)
        ctk.CTkLabel(
            header_box,
            text="Nombre del Proyecto",
            font=ctk.CTkFont(weight="bold"),
            width=450,
            anchor="w",
        ).pack(side="left", padx=12)
        ctk.CTkLabel(
            header_box,
            text="Acciones",
            font=ctk.CTkFont(weight="bold"),
            width=120,
            anchor="center",
        ).pack(side="right", padx=12)

        res = obtener_proyectos()
        proyectos = res.get("proyectos", [])

        if not proyectos:
            ctk.CTkLabel(
                self.scroll_projects,
                text="Aún no hay proyectos registrados.",
                text_color="gray",
            ).pack(pady=20)
            return

        for proj in proyectos:
            row = ctk.CTkFrame(self.scroll_projects, fg_color="#0F172A", corner_radius=6)
            row.pack(fill="x", pady=4, padx=4)

            ctk.CTkLabel(
                row,
                text=f"📂 {proj['nombre']}",
                font=ctk.CTkFont(size=13, weight="bold"),
                anchor="w",
            ).pack(side="left", padx=12, pady=8)

            ctk.CTkButton(
                row,
                text="Eliminar",
                fg_color="#B91C1C",
                hover_color="#991B1B",
                width=95,
                command=lambda pid=proj["id"]: self.delete_project_action(pid),
            ).pack(side="right", padx=12, pady=6)