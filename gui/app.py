import customtkinter as ctk
from gui.views.register_view import RegisterView  # <-- Importar la nueva vista

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class MainApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Sistema de Control de Acceso - Laboratorio")
        self.geometry("1000x650")
        self.minsize(900, 550)

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Panel Lateral
        self.sidebar_frame = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(4, weight=1)

        self.logo_label = ctk.CTkLabel(self.sidebar_frame, text="LAB CONTROL", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        self.btn_access = ctk.CTkButton(self.sidebar_frame, text="Checador / Acceso", command=self.show_access_view)
        self.btn_access.grid(row=1, column=0, padx=20, pady=10)

        self.btn_register = ctk.CTkButton(self.sidebar_frame, text="Registrar Usuario", command=self.show_register_view)
        self.btn_register.grid(row=2, column=0, padx=20, pady=10)

        # Área Principal
        self.main_content = ctk.CTkFrame(self, corner_radius=10)
        self.main_content.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        self.main_content.grid_columnconfigure(0, weight=1)
        self.main_content.grid_rowconfigure(0, weight=1)

        self.show_register_view()

    def clear_main_content(self):
        for widget in self.main_content.winfo_children():
            widget.destroy()

    def show_access_view(self):
        self.clear_main_content()
        lbl = ctk.CTkLabel(self.main_content, text="[ Vista de Checador Facial / Entrada y Salida ]", font=ctk.CTkFont(size=18))
        lbl.pack(expand=True)

    def show_register_view(self):
        self.clear_main_content()
        # Cargar la vista de registro integrada
        register_frame = RegisterView(self.main_content, controller=self)
        register_frame.pack(fill="both", expand=True)

if __name__ == "__main__":
    app = MainApp()
    app.mainloop()