# Sistema de Control de Acceso por Reconocimiento Facial

Sistema en Python para registrar entradas y salidas de un laboratorio en Windows 11 utilizando MediaPipe y Bases de Datos Vectoriales.

# Módulo 2: Bases de Datos y Lógica de Negocio (`database_module`)

Este paquete gestiona el almacenamiento local persistente del sistema de asistencia (SQLite mediante SQLAlchemy para registros y ChromaDB para biometría facial). 

**Nota de arquitectura:** Ninguna función pública lanza excepciones hacia la interfaz gráfica; todas devuelven un diccionario estándar con `ok`, `codigo` y `mensaje`.

---

## 📦 1. Instalación de dependencias
Desde la raíz del proyecto con el entorno virtual activado:
```bash
pip install -r requirements.txt
```

---

## 🎥 2. Contrato para DEV #1 (Visión y Biometría)
* **Orden estricto de los 5 vectores en el registro:** Si envías una lista o matriz `numpy` de forma `(5, D)`, el orden debe ser exactamente:
  1. `frente`
  2. `izquierda`
  3. `derecha`
  4. `arriba`
  5. `abajo`
* **Alternativa recomendada (Diccionario):** Puedes enviar un diccionario usando el `Enum` importable para evitar errores de orden:
  ```python
  from database_module import PoseFacial

  vectores = {
      PoseFacial.FRENTE: emb_frente,
      PoseFacial.IZQUIERDA: emb_izq,
      PoseFacial.DERECHA: emb_der,
      PoseFacial.ARRIBA: emb_arriba,
      PoseFacial.ABAJO: emb_abajo,
  }
  ```
* **Modelo de DeepFace:** Confirma si usarás `Facenet512` (umbral por defecto `0.70` ya calibrado) o `ArcFace` (requiere bajar el umbral de similitud a `~0.35`).

---

## 🖥️ 3. Contrato para DEV #3 (Interfaz Gráfica e Integración)

### A. Llenar el ComboBox de Roles
No escribas los roles a mano; impórtalos directamente para garantizar compatibilidad con la base de datos:
```python
from database_module import RolUsuario, TipoAcceso

opciones_rol = RolUsuario.valores()  # ['Becario', 'Practicante', 'Prestador de servicio', 'Alumno', 'Maestro']
```

### B. Al arrancar la aplicación (Auditoría inicial)
Ejecuta esto una vez al iniciar el programa para limpiar posibles vectores huérfanos por cortes de luz previos:
```python
from database_module import verificar_consistencia

verificar_consistencia(reparar=True)
```

### C. Registrar un nuevo usuario
```python
from database_module import registrar_nuevo_usuario

res = registrar_nuevo_usuario(
    nombre="Rodrigo Santana Gómez",
    rol="Alumno",  # Acepta texto o RolUsuario.ALUMNO
    embeddings=vectores_dev1
)
# Retorna: {"ok": True, "codigo": "USUARIO_REGISTRADO", "mensaje": "...", "usuario": {...}}
```

### D. Registrar Entrada / Salida
```python
from database_module import registrar_acceso

res = registrar_acceso(
    embedding=vector_actual_dev1,
    tipo_acceso="Entrada"  # Acepta "Entrada", "Salida" o TipoAcceso.ENTRADA
)

if res["ok"]:
    print(res["mensaje"])  # Ej. "Entrada registrada: Rodrigo Santana Gómez - Alumno - 08:30 AM"
else:
    print(res["codigo"], res["mensaje"])  # Ej. "ROSTRO_NO_RECONOCIDO"
```

### E. Consultar Vista Diaria (Tabla del Dashboard)
```python
from database_module import obtener_registros_del_dia

res = obtener_registros_del_dia(mas_recientes_primero=True)
# res["registros"] contiene una lista de diccionarios con:
# id_registro, id_usuario, nombre_completo, rol, tipo, fecha_hora, hora ("08:30 AM")
```

---

## 🚦 4. Códigos de Respuesta (`res["codigo"]`)
Puedes usar estos códigos estables para decidir qué color o alerta mostrar en CustomTkinter:

| Código | `ok` | Significado |
| :--- | :---: | :--- |
| `USUARIO_REGISTRADO` | `True` | Usuario y 5 vectores guardados con éxito. |
| `ACCESO_REGISTRADO` | `True` | Rostro identificado y acceso guardado en bitácora. |
| `REGISTROS_OBTENIDOS` | `True` | Consulta diaria exitosa (puede venir vacía `[]`). |
| `ROSTRO_NO_RECONOCIDO` | `False` | El rostro no supera el umbral de similitud. |
| `SIN_USUARIOS` | `False` | No hay ningún usuario registrado en el sistema aún. |
| `DATOS_INVALIDOS` | `False` | Nombre vacío, rol inválido o vectores corruptos. |
| `ERROR_BASE_DATOS` | `False` | Fallo de lectura/escritura en disco. |
