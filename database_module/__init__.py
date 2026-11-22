"""
database_module
===============
Módulo 2 del sistema de bitácora de asistencia por reconocimiento facial:
bases de datos relacional (SQLite) y vectorial (ChromaDB) + lógica de negocio.

API pública (todo se importa desde ``database_module``)
-------------------------------------------------------
Funciones de negocio (devuelven siempre un ``dict`` con ``ok``, ``codigo`` y ``mensaje``;
nunca lanzan excepciones; ver el contrato completo en ``database_module.service``):

    registrar_nuevo_usuario(nombre, rol, embeddings)
    registrar_acceso(embedding, tipo_acceso)
    obtener_registros_del_dia(fecha=None)
    eliminar_usuario(id_usuario)
    verificar_consistencia(reparar=False)

Enums compartidos:

    RolUsuario   -> valores para el ComboBox: ``RolUsuario.valores()``
    TipoAcceso   -> ``TipoAcceso.ENTRADA`` / ``TipoAcceso.SALIDA``
    PoseFacial   -> orden de los 5 embeddings: frente, izquierda, derecha, arriba, abajo

Uso para el Dev 1 (Visión y Biometría)::

    import numpy as np
    from database_module import registrar_nuevo_usuario, registrar_acceso

    # embeddings: matriz (5, D) en el orden frente, izquierda, derecha, arriba, abajo
    respuesta = registrar_nuevo_usuario("Ana Pérez", "Alumno", embeddings)

Uso para el Dev 3 (GUI), desde un hilo secundario::

    from database_module import RolUsuario, registrar_acceso, obtener_registros_del_dia

    combo_roles.configure(values=RolUsuario.valores())

    r = registrar_acceso(embedding, "Entrada")
    if r["ok"]:
        mostrar_alerta(r["mensaje"])        # "Entrada registrada: Ana Pérez - Alumno - 08:30 AM"
    else:
        mostrar_error(r["mensaje"])         # decidir por r["codigo"] si hace falta

    tabla = obtener_registros_del_dia()["registros"]

Configuración (opcional, por variables de entorno):

    ASISTENCIA_DB_PATH      ruta del archivo SQLite   (por defecto data/asistencia.db)
    ASISTENCIA_CHROMA_PATH  carpeta de ChromaDB       (por defecto data/chroma_storage)

Notas:
    * Los modelos ORM (``Usuario``, ``Log``, ``Base``) NO forman parte de la API pública:
      la GUI y el módulo de visión no necesitan SQLAlchemy. Siguen disponibles en
      ``database_module.models`` para uso interno y pruebas.
    * Este paquete usa ``logging`` bajo el nombre ``database_module``. La aplicación
      principal decide cómo configurarlo (p. ej. ``logging.basicConfig(level=logging.INFO)``).
    * Al cerrar la aplicación se puede llamar a ``reset_servicio()`` para liberar las
      conexiones de ambas bases.
"""

import logging

from .relational_db import (
    RelationalDatabase,
    RelationalDBError,
    get_database,
)
from .service import (
    AsistenciaService,
    eliminar_usuario,
    get_servicio,
    obtener_registros_del_dia,
    registrar_acceso,
    registrar_nuevo_usuario,
    reset_servicio,
    verificar_consistencia,
)
from .models import RolUsuario, TipoAcceso
from .vector_db import (
    PoseFacial,
    ResultadoBusqueda,
    VectorDatabase,
    VectorDBError,
    get_vector_database,
)

# Buena práctica en paquetes reutilizables: sin handlers propios, la app decide el logging.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__version__ = "1.0.0"

__all__ = [
    # --- API de negocio (Dev 1 y Dev 3) ---
    "registrar_nuevo_usuario",
    "registrar_acceso",
    "obtener_registros_del_dia",
    "eliminar_usuario",
    "verificar_consistencia",
    # --- Enums compartidos ---
    "RolUsuario",
    "TipoAcceso",
    "PoseFacial",
    # --- Servicio y ciclo de vida ---
    "AsistenciaService",
    "get_servicio",
    "reset_servicio",
    # --- Acceso avanzado a cada base (pruebas / diagnóstico) ---
    "RelationalDatabase",
    "get_database",
    "RelationalDBError",
    "VectorDatabase",
    "get_vector_database",
    "VectorDBError",
    "ResultadoBusqueda",
    "__version__",
]