"""
database_module
===============
Módulo 2 del sistema de bitácora de asistencia por reconocimiento facial.
"""

import logging

from .relational_db import (
    RelationalDatabase,
    RelationalDBError,
    get_database,
)
from .service import (
    AsistenciaService,
    asignar_proyecto_usuario,
    crear_proyecto,
    eliminar_proyecto,
    eliminar_usuario,
    get_servicio,
    obtener_proyectos,
    obtener_registros_del_dia,
    obtener_reporte_tiempos,
    obtener_usuarios,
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

logging.getLogger(__name__).addHandler(logging.NullHandler())

__version__ = "1.0.0"

__all__ = [
    "registrar_nuevo_usuario",
    "registrar_acceso",
    "obtener_registros_del_dia",
    "obtener_usuarios",
    "eliminar_usuario",
    "verificar_consistencia",
    "crear_proyecto",
    "eliminar_proyecto",
    "obtener_proyectos",
    "asignar_proyecto_usuario",
    "obtener_reporte_tiempos",
    "RolUsuario",
    "TipoAcceso",
    "PoseFacial",
    "AsistenciaService",
    "get_servicio",
    "reset_servicio",
    "RelationalDatabase",
    "get_database",
    "RelationalDBError",
    "VectorDatabase",
    "get_vector_database",
    "VectorDBError",
    "ResultadoBusqueda",
    "__version__",
]