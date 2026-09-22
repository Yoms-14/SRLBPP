import customtkinter as ctk

# Configuración del tema visual de Windows 11
ctk.set_appearance_mode("Dark")  # Opciones: "System", "Dark", "Light"
ctk.set_default_color_theme("blue")

class MainApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Configuración de la ventana principal
        self.title("Sistema de Control de Acceso - Laboratorio")
        self.geometry("1000x650")
        self.minsize(800, 500)

        # Contenedor Principal (Panel Lateral + Panel de Contenido)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- PANEL LATERAL DE NAVEGACIÓN ---
        self.sidebar_frame = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(4, weight=1)

        self.logo_label = ctk.CTkLabel(self.sidebar_frame, text="LAB CONTROL", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        self.btn_access = ctk.CTkButton(self.sidebar_frame, text="Checador / Acceso", command=self.show_access_view)
        self.btn_access.grid(row=1, column=0, padx=20, pady=10)

        self.btn_register = ctk.CTkButton(self.sidebar_frame, text="Registrar Usuario", command=self.show_register_view)
        self.btn_register.grid(row=2, column=0, padx=20, pady=10)

        # --- ÁREA DE CONTENIDO PRINCIPAL ---
        self.main_content = ctk.CTkFrame(self, corner_radius=10)
        self.main_content.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")

        # Cargar vista inicial
        self.show_access_view()

    def clear_main_content(self):
        """Limpia el panel principal para cambiar de vista."""
        for widget in self.main_content.winfo_children():
            widget.destroy()

    def show_access_view(self):
        """Pantalla para checar entrada/salida diario."""
        self.clear_main_content()
        lbl = ctk.CTkLabel(self.main_content, text="[ Vista de Checador Facial / Cámara ]", font=ctk.CTkFont(size=18))
        lbl.pack(expand=True)

    def show_register_view(self):
        """Pantalla para registro con 5 tomas."""
        self.clear_main_content()
        lbl = ctk.CTkLabel(self.main_content, text="[ Vista de Registro de Nuevos Usuarios ]", font=ctk.CTkFont(size=18))
        lbl.pack(expand=True)

if __name__ == "__main__":
    app = MainApp()
    app.mainloop()