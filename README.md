# 🛡️ LAB CONTROL — Sistema de Control de Acceso por Reconocimiento Facial

Aplicación de escritorio para **Windows** diseñada para gestionar el registro de entradas y salidas de personal, alumnos e investigadores en un laboratorio mediante **reconocimiento facial biométrico en tiempo real**.

---

## 📷 Configuración y Cambio de Cámara

En la esquina superior derecha de las pantallas **Checador / Acceso** y **Registrar Usuario** encontrarás el campo **`Cámara / URL:`**, donde puedes elegir la cámara que utilizará el sistema:

* **Cámara Web integrada o USB:** Escribe el índice numérico de la cámara (por ejemplo `0` para la cámara principal o `1` para una cámara USB externa) y haz clic en **Guardar**.
* **Teléfono móvil con DroidCam (Wi-Fi / IP):**
  1. Abre la app **DroidCam** en tu teléfono conectado a la misma red Wi-Fi que la computadora.
  2. Copia la dirección **WiFi IP Cam** que muestra la aplicación (por ejemplo: `http://192.168.1.33:4747/video`).
  3. Pégala en el campo **`Cámara / URL:`** y presiona **Guardar**.

*(El cambio se aplica automáticamente tanto en el Checador como en el Registro de Usuarios).*

---

## ✨ Características Principales

* **🕒 Checador Biométrico en Tiempo Real:** Registro rápido de **Entrada** y **Salida** con encendido de cámara bajo demanda, validación de movimientos consecutivos (evita entradas o salidas duplicadas) y bitácora del día en vivo.
* **👤 Alta Biométrica Multi-Ángulo:** Captura automática guiada de 3 poses (**Frente**, **Izquierda** y **Derecha**) para construir un perfil facial robusto. Incluye validación automática para impedir registros duplicados tanto por **nombre** como por **rostro**.
* **📷 Compatibilidad Flexible de Cámaras:** Soporta cámaras web locales USB (`0`, `1`, etc.) y cámaras IP / teléfonos móviles mediante **DroidCam** (`http://<IP>:4747/video`).
* **📊 Panel de Administración Protegido:**
  * **Reporte de Tiempos:** Cálculo automático de horas acumuladas y sesiones completadas por usuario y proyecto en cualquier rango de fechas.
  * **Bitácora Diaria:** Consulta histórica de movimientos por fecha.
  * **Gestión de Usuarios:** Cambio de rol (`Alumno`, `Investigador`, `Servicio Social`, etc.), asignación de proyecto y baja completa (elimina registros de SQLite y vectores de ChromaDB).
  * **Gestión de Proyectos:** Creación y eliminación de proyectos activos del laboratorio.
* **🔄 Persistencia Híbrida y Auto-Auditoría:** Sincronización automática al iniciar entre **SQLite** (datos relacionales y bitácoras) y **ChromaDB** (búsqueda vectorial por similitud coseno).

---

## 🧠 Arquitectura y Tecnologías

| Componente | Tecnología | Descripción |
| :--- | :--- | :--- |
| **Detección Facial** | **OpenCV YuNet** (`ONNX`) | Detección de rostro y extracción de 5 puntos clave (*landmarks*) en tiempo real. |
| **Extracción Biométrica** | **OpenCV SFace** (`ONNX`) | Alineación geométrica (`alignCrop`) y generación de embeddings normalizados de **128 dimensiones**. |
| **Base de Datos Vectorial** | **ChromaDB** | Almacenamiento persistente local con índice HNSW y métrica de similitud coseno. |
| **Base de Datos Relacional** | **SQLite + SQLAlchemy** | Gestión de usuarios, roles, proyectos y registros históricos de acceso. |
| **Interfaz Gráfica** | **CustomTkinter** | Interfaz moderna en modo oscuro con procesamiento multihilo para evitar bloqueos de video. |

---

## 🚀 Opción 1: Instalación Rápida (Sin Python)

Si solo deseas utilizar la aplicación en Windows:

1. Ve a la sección **[Releases](../../releases)** de este repositorio.
2. Descarga el archivo `.zip` de la última versión disponible (por ejemplo, `LabControl.zip`).
3. Descomprime la carpeta en tu computadora.
4. Ejecuta **`LabControl.exe`**.

> **🔑 Credencial por defecto:** La contraseña para ingresar al **Panel Admin / Tiempos** es `1234`.

---

## 💻 Opción 2: Ejecución desde Código Fuente

### Requisitos Previos
* **Windows 10 / 11**
* **Python 3.11 o superior**

### Pasos de Instalación

1. **Clona el repositorio:**
   
```bash
   git clone <URL_DE_TU_REPOSITORIO>
   cd SRLBPP
   
```

2. **Crea y activa un entorno virtual:**
   
```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   
```

3. **Instala las dependencias:**
   
```powershell
   pip install -r requirements.txt
   
```

4. **Inicia la aplicación:**
   
```powershell
   python main.py
   
```
   *(Nota: En el primer arranque, si la carpeta `models/` está vacía, el sistema descargará automáticamente los modelos `face_detection_yunet_2023mar.onnx` y `face_recognition_sface_2021dec.onnx`).*

---

## 📦 Compilar Ejecutable (`.exe`)

Para generar tu propia distribución independiente con **PyInstaller**:

```powershell
pip install pyinstaller
pyinstaller --noconfirm --onedir --windowed --name "LabControl" `
  --collect-all customtkinter `
  --collect-all chromadb `
  --add-data "models;models" `
  main.py
```

El ejecutable listo para distribuir se generará dentro de `dist/LabControl/`.

---

## 📁 Estructura del Proyecto

```text
SRLBPP/
├── main.py                     # Punto de entrada de la aplicación
├── requirements.txt            # Dependencias del proyecto
├── models/                     # Modelos ONNX (YuNet y SFace)
├── data/                       # Almacenamiento local (SQLite y ChromaDB, generado al ejecutar)
├── database_module/            # Capa de persistencia híbrida
│   ├── models.py               # Modelos SQLAlchemy (Usuario, Proyecto, Log)
│   ├── relational_db.py        # Conexión y sesiones de SQLite
│   ├── vector_db.py            # Gestión de embeddings en ChromaDB
│   └── service.py              # Lógica de negocio, validación biométrica y reportes
├── src/vision/                 # Módulo de visión por computadora
│   ├── camera.py               # Captura de video (USB / DroidCam MJPEG)
│   ├── pose_validator.py       # Validación de centrado y orientación (Frente, Izq, Der)
│   └── biometric_extractor.py  # Extracción y comparación de vectores SFace
└── gui/                        # Interfaz gráfica (CustomTkinter)
    ├── app.py                  # Ventana principal y navegación
    └── views/
        ├── access_view.py      # Vista de checador de Entrada / Salida
        ├── register_view.py    # Vista de registro facial multi-pose
        └── admin_view.py       # Panel de administración, reportes y proyectos
```
