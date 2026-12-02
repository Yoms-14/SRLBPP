"""
service.py
==========
API de lógica de negocio del Módulo 2: une SQLite (relacional) y ChromaDB (vectorial).
"""

import logging
import threading
import uuid
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from .models import Log, Proyecto, RolUsuario, TipoAcceso, Usuario, generar_uuid
from .relational_db import RelationalDatabase, RelationalDBError, get_database
from .relational_db import reset_default_database
from .vector_db import (
    PoseFacial,
    VectorDatabase,
    VectorDBError,
    get_vector_database,
    reset_default_vector_database,
)

__all__ = [
    "AsistenciaService",
    "get_servicio",
    "reset_servicio",
    "registrar_nuevo_usuario",
    "registrar_acceso",
    "obtener_registros_del_dia",
    "eliminar_usuario",
    "verificar_consistencia",
    "crear_proyecto",
    "obtener_proyectos",
    "asignar_proyecto_usuario",
    "obtener_reporte_tiempos",
]

logger = logging.getLogger(__name__)

EmbeddingsRegistro = Mapping[PoseFacial | str, ArrayLike] | Sequence[ArrayLike] | np.ndarray

_MSG_ERROR_RELACIONAL = (
    "Ocurrió un problema con la base de datos de usuarios. "
    "Intenta de nuevo o contacta al administrador."
)
_MSG_ERROR_VECTORIAL = (
    "Ocurrió un problema con la base de datos de rostros. "
    "Intenta de nuevo o contacta al administrador."
)
_MSG_ERROR_INTERNO = "Ocurrió un error inesperado. Intenta de nuevo o contacta al administrador."


def _ok(codigo: str, mensaje: str, **datos: Any) -> dict[str, Any]:
    return {"ok": True, "codigo": codigo, "mensaje": mensaje, **datos}


def _error(
    codigo: str, mensaje: str, detalle: str | None = None, **datos: Any
) -> dict[str, Any]:
    return {"ok": False, "codigo": codigo, "mensaje": mensaje, "detalle": detalle, **datos}


def _traducir_excepcion(exc: Exception, accion: str) -> dict[str, Any]:
    detalle = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, ValueError):
        logger.info("Datos inválidos al %s: %s", accion, exc)
        return _error("DATOS_INVALIDOS", str(exc), detalle)
    if isinstance(exc, VectorDBError):
        logger.error("Fallo de ChromaDB al %s: %s", accion, exc)
        return _error("ERROR_BASE_VECTORIAL", _MSG_ERROR_VECTORIAL, detalle)
    if isinstance(exc, (SQLAlchemyError, RelationalDBError)):
        logger.error("Fallo de SQLite al %s: %s", accion, exc)
        return _error("ERROR_BASE_RELACIONAL", _MSG_ERROR_RELACIONAL, detalle)
    logger.exception("Error inesperado al %s", accion)
    return _error("ERROR_INTERNO", _MSG_ERROR_INTERNO, detalle)


def _formatear_hora(momento: datetime) -> str:
    hora12 = momento.hour % 12 or 12
    sufijo = "AM" if momento.hour < 12 else "PM"
    return f"{hora12:02d}:{momento.minute:02d} {sufijo}"


def _resolver_fecha(fecha: date | datetime | str | None) -> date:
    if fecha is None:
        return datetime.now().date()
    if isinstance(fecha, datetime):
        return fecha.date()
    if isinstance(fecha, date):
        return fecha
    if isinstance(fecha, str):
        try:
            return date.fromisoformat(fecha.strip())
        except ValueError as exc:
            raise ValueError(
                f"Fecha inválida: {fecha!r}. Usa el formato AAAA-MM-DD (p. ej. 2026-11-22)."
            ) from exc
    raise ValueError(
        f"La fecha debe ser date, datetime o texto AAAA-MM-DD (recibido: {type(fecha).__name__})."
    )


class AsistenciaService:
    """Lógica de negocio que coordina SQLite y ChromaDB."""

    def __init__(
        self,
        relational_db: RelationalDatabase | None = None,
        vector_db: VectorDatabase | None = None,
        *,
        umbral_similitud: float | None = None,
    ) -> None:
        self._rdb: RelationalDatabase = (
            relational_db if relational_db is not None else get_database()
        )
        self._vdb: VectorDatabase = (
            vector_db if vector_db is not None else get_vector_database()
        )
        self._umbral = umbral_similitud
        self._lock_usuarios = threading.RLock()

    # -- Registro de usuario ------------------------------------------------
    def registrar_nuevo_usuario(
        self,
        nombre: str,
        rol: RolUsuario | str,
        embeddings: EmbeddingsRegistro,
        id_proyecto: str | None = None,
    ) -> dict[str, Any]:
        """Registra un usuario nuevo en SQLite y sus 5 embeddings en ChromaDB."""
        uid = generar_uuid()

        try:
            usuario = Usuario(
                id=uid,
                nombre_completo=nombre,
                rol=rol,
                id_proyecto=id_proyecto or None,
            )
        except ValueError as exc:
            return _traducir_excepcion(exc, "validar el registro de usuario")

        vectores_guardados = False
        try:
            with self._lock_usuarios:
                with self._rdb.session_scope() as session:
                    if id_proyecto:
                        proy = session.get(Proyecto, id_proyecto)
                        if proy is None:
                            return _error("DATOS_INVALIDOS", "El proyecto seleccionado no existe.")
                    session.add(usuario)
                    session.flush()
                    self._vdb.guardar_embeddings(uid, embeddings)
                    vectores_guardados = True
                    datos_usuario = usuario.to_dict()
        except Exception as exc:  # noqa: BLE001
            if vectores_guardados:
                self._compensar_vectores(uid)
            return _traducir_excepcion(exc, "registrar un usuario nuevo")

        logger.info("Usuario registrado: %s (rol=%s).", uid, datos_usuario["rol"])
        return _ok(
            "USUARIO_REGISTRADO",
            "Usuario registrado con éxito.",
            usuario=datos_usuario,
        )

    # -- Registro de acceso -------------------------------------------------
    def registrar_acceso(
        self,
        embedding: ArrayLike,
        tipo_acceso: TipoAcceso | str,
        *,
        fecha_hora: datetime | None = None,
    ) -> dict[str, Any]:
        """Identifica al usuario por su rostro y registra una entrada o salida."""
        try:
            tipo = (
                tipo_acceso
                if isinstance(tipo_acceso, TipoAcceso)
                else TipoAcceso.desde_texto(tipo_acceso)
            )
            busqueda = self._vdb.buscar_vecino_mas_cercano(
                embedding, umbral_similitud=self._umbral
            )
        except Exception as exc:  # noqa: BLE001
            return _traducir_excepcion(exc, "buscar el rostro")

        if not busqueda.reconocido or busqueda.id_usuario is None:
            logger.info(
                "Rostro desconocido (similitud=%.3f, umbral=%.2f).",
                busqueda.similitud,
                busqueda.umbral,
            )
            return _error(
                "ROSTRO_DESCONOCIDO",
                "Rostro no reconocido. Si aún no estás registrado, solicita tu registro.",
                similitud=busqueda.similitud,
            )

        respuesta: dict[str, Any] | None = None
        try:
            with self._rdb.session_scope() as session:
                usuario = session.get(Usuario, busqueda.id_usuario)
                if usuario is not None:
                    registro = Log(
                        id_usuario=usuario.id,
                        tipo=tipo,
                        fecha_hora=fecha_hora or datetime.now(),
                    )
                    session.add(registro)
                    session.flush()
                    hora = _formatear_hora(registro.fecha_hora)
                    respuesta = _ok(
                        "ACCESO_REGISTRADO",
                        f"{tipo.value} registrada: {usuario.nombre_completo} - "
                        f"{usuario.rol.value} - {hora}",
                        usuario=usuario.to_dict(),
                        registro={**registro.to_dict(), "hora": hora},
                        similitud=busqueda.similitud,
                    )
        except Exception as exc:  # noqa: BLE001
            return _traducir_excepcion(exc, "registrar el acceso")

        if respuesta is None:
            logger.error(
                "Inconsistencia: el usuario %s tiene vectores pero no existe en SQLite. "
                "Ejecuta verificar_consistencia(reparar=True).",
                busqueda.id_usuario,
            )
            return _error(
                "INCONSISTENCIA_DATOS",
                "Se detectó un problema en los datos del sistema. Contacta al administrador.",
                f"Vectores huérfanos del usuario {busqueda.id_usuario}.",
            )
        return respuesta

    # -- Eliminación de usuario ---------------------------------------------
    def eliminar_usuario(self, id_usuario: str) -> dict[str, Any]:
        """Elimina un usuario de SQLite (y sus logs) y todos sus vectores de ChromaDB."""
        try:
            uid = str(uuid.UUID(str(id_usuario).strip()))
        except ValueError:
            return _error("DATOS_INVALIDOS", "El identificador de usuario no es válido.")

        vectores_eliminados = 0
        vectores_borrados = False
        encontrado = False
        datos_usuario: dict[str, str] = {}
        try:
            with self._lock_usuarios:
                with self._rdb.session_scope() as session:
                    usuario = session.get(Usuario, uid)
                    if usuario is not None:
                        encontrado = True
                        datos_usuario = usuario.to_dict()
                        session.delete(usuario)
                        session.flush()
                    vectores_eliminados = self._vdb.eliminar_embeddings(uid)
                    vectores_borrados = vectores_eliminados > 0
        except Exception as exc:  # noqa: BLE001
            if vectores_borrados:
                logger.critical(
                    "Los vectores del usuario %s se eliminaron pero SQLite no confirmó el "
                    "borrado. El usuario existe sin vectores: debe volver a registrarse.",
                    uid,
                )
            return _traducir_excepcion(exc, "eliminar un usuario")

        if not encontrado:
            return _error(
                "USUARIO_NO_ENCONTRADO",
                "El usuario no existe.",
                f"UUID {uid} no está en SQLite; vectores purgados: {vectores_eliminados}.",
            )
        logger.info("Usuario eliminado: %s (%d vectores).", uid, vectores_eliminados)
        return _ok(
            "USUARIO_ELIMINADO",
            f"Usuario eliminado: {datos_usuario['nombre_completo']}.",
            usuario=datos_usuario,
            vectores_eliminados=vectores_eliminados,
        )

    # -- Consulta de la bitácora --------------------------------------------
    def obtener_registros_del_dia(
        self,
        fecha: date | datetime | str | None = None,
        *,
        mas_recientes_primero: bool = False,
    ) -> dict[str, Any]:
        """Devuelve los accesos de un día, listos para llenar la tabla de la GUI."""
        try:
            dia = _resolver_fecha(fecha)
            inicio = datetime.combine(dia, datetime.min.time())
            fin = inicio + timedelta(days=1)
            orden = (
                (Log.fecha_hora.desc(), Log.id_registro.desc())
                if mas_recientes_primero
                else (Log.fecha_hora.asc(), Log.id_registro.asc())
            )
            consulta = (
                select(
                    Log.id_registro,
                    Log.id_usuario,
                    Log.tipo,
                    Log.fecha_hora,
                    Usuario.nombre_completo,
                    Usuario.rol,
                )
                .join(Usuario, Usuario.id == Log.id_usuario)
                .where(Log.fecha_hora >= inicio, Log.fecha_hora < fin)
                .order_by(*orden)
            )
            with self._rdb.session_scope() as session:
                filas = session.execute(consulta).all()
        except Exception as exc:  # noqa: BLE001
            return _traducir_excepcion(exc, "consultar los registros del día")

        registros = [
            {
                "id_registro": fila.id_registro,
                "id_usuario": fila.id_usuario,
                "nombre_completo": fila.nombre_completo,
                "rol": fila.rol.value,
                "tipo": fila.tipo.value,
                "fecha_hora": fila.fecha_hora.isoformat(timespec="seconds"),
                "hora": _formatear_hora(fila.fecha_hora),
            }
            for fila in filas
        ]
        total = len(registros)
        fecha_txt = f"{dia.day:02d}/{dia.month:02d}/{dia.year}"
        if total == 0:
            mensaje = f"No hay registros el {fecha_txt}."
        elif total == 1:
            mensaje = f"1 registro el {fecha_txt}."
        else:
            mensaje = f"{total} registros el {fecha_txt}."
        return _ok(
            "REGISTROS_OBTENIDOS",
            mensaje,
            fecha=dia.isoformat(),
            total=total,
            registros=registros,
        )

    # -- Gestión de Proyectos y Reporte de Tiempos --------------------------
    def crear_proyecto(self, nombre: str) -> dict[str, Any]:
        """Crea un proyecto nuevo en la base de datos."""
        try:
            proyecto = Proyecto(nombre=nombre)
        except ValueError as exc:
            return _traducir_excepcion(exc, "validar proyecto")

        try:
            with self._rdb.session_scope() as session:
                session.add(proyecto)
                session.flush()
                datos = proyecto.to_dict()
        except IntegrityError:
            return _error("DATOS_INVALIDOS", f"Ya existe un proyecto llamado '{proyecto.nombre}'.")
        except Exception as exc:  # noqa: BLE001
            return _traducir_excepcion(exc, "crear proyecto")

        return _ok(
            "PROYECTO_CREADO",
            f"Proyecto '{datos['nombre']}' registrado exitosamente.",
            proyecto=datos,
        )

    def obtener_proyectos(self) -> dict[str, Any]:
        """Devuelve la lista de proyectos ordenados alfabéticamente."""
        try:
            with self._rdb.session_scope() as session:
                filas = session.scalars(select(Proyecto).order_by(Proyecto.nombre)).all()
                proyectos = [p.to_dict() for p in filas]
        except Exception as exc:  # noqa: BLE001
            return _traducir_excepcion(exc, "consultar proyectos")

        return _ok("PROYECTOS_OBTENIDOS", "Proyectos obtenidos.", proyectos=proyectos)

    def asignar_proyecto_usuario(self, id_usuario: str, id_proyecto: str | None) -> dict[str, Any]:
        """Asigna o desasigna (id_proyecto=None) un proyecto a un usuario."""
        try:
            with self._rdb.session_scope() as session:
                usuario = session.get(Usuario, id_usuario)
                if usuario is None:
                    return _error("USUARIO_NO_ENCONTRADO", "El usuario no existe.")
                if id_proyecto:
                    proyecto = session.get(Proyecto, id_proyecto)
                    if proyecto is None:
                        return _error("DATOS_INVALIDOS", "El proyecto no existe.")
                    usuario.id_proyecto = proyecto.id
                else:
                    usuario.id_proyecto = None
                session.flush()
                datos = usuario.to_dict()
        except Exception as exc:  # noqa: BLE001
            return _traducir_excepcion(exc, "asignar proyecto")

        return _ok("PROYECTO_ASIGNADO", "Proyecto actualizado correctamente.", usuario=datos)

    def obtener_reporte_tiempos(
        self,
        fecha_inicio: date | datetime | str,
        fecha_fin: date | datetime | str,
    ) -> dict[str, Any]:
        """Calcula el tiempo acumulado por usuario emparejando Entrada -> Salida."""
        try:
            d_ini = _resolver_fecha(fecha_inicio)
            d_fin = _resolver_fecha(fecha_fin)
            if d_fin < d_ini:
                return _error("DATOS_INVALIDOS", "La fecha final no puede ser menor a la inicial.")

            inicio_dt = datetime.combine(d_ini, datetime.min.time())
            fin_dt = datetime.combine(d_fin + timedelta(days=1), datetime.min.time())

            with self._rdb.session_scope() as session:
                usuarios = session.scalars(select(Usuario).order_by(Usuario.nombre_completo)).all()
                logs = session.scalars(
                    select(Log)
                    .where(Log.fecha_hora >= inicio_dt, Log.fecha_hora < fin_dt)
                    .order_by(Log.id_usuario, Log.fecha_hora.asc(), Log.id_registro.asc())
                ).all()

                logs_por_usuario: dict[str, list[Log]] = {}
                for lg in logs:
                    logs_por_usuario.setdefault(lg.id_usuario, []).append(lg)

                reporte = []
                for u in usuarios:
                    total_segundos = 0.0
                    entrada_pendiente: datetime | None = None
                    sesiones = 0

                    for lg in logs_por_usuario.get(u.id, []):
                        if lg.tipo == TipoAcceso.ENTRADA:
                            entrada_pendiente = lg.fecha_hora
                        elif lg.tipo == TipoAcceso.SALIDA and entrada_pendiente is not None:
                            delta = (lg.fecha_hora - entrada_pendiente).total_seconds()
                            if delta > 0:
                                total_segundos += delta
                                sesiones += 1
                            entrada_pendiente = None

                    minutos_totales = int(total_segundos // 60)
                    horas = minutos_totales // 60
                    minutos = minutos_totales % 60

                    reporte.append(
                        {
                            "id_usuario": u.id,
                            "nombre_completo": u.nombre_completo,
                            "rol": u.rol.value,
                            "proyecto": u.proyecto.nombre if u.proyecto else "Sin asignar",
                            "sesiones_completas": sesiones,
                            "minutos_totales": minutos_totales,
                            "tiempo_formateado": f"{horas:02d} hrs {minutos:02d} min",
                        }
                    )
        except Exception as exc:  # noqa: BLE001
            return _traducir_excepcion(exc, "generar reporte de tiempos")

        return _ok(
            "REPORTE_GENERADO",
            f"Reporte del {d_ini.isoformat()} al {d_fin.isoformat()}",
            reporte=reporte,
        )

    # -- Auditoría de consistencia ------------------------------------------
    def verificar_consistencia(self, *, reparar: bool = False) -> dict[str, Any]:
        """Compara los usuarios de SQLite con los de ChromaDB."""
        try:
            with self._lock_usuarios:
                with self._rdb.session_scope() as session:
                    ids_relacional = set(session.scalars(select(Usuario.id)).all())
                ids_vectorial = self._vdb.listar_ids_usuarios()

                huerfanos = sorted(ids_vectorial - ids_relacional)
                sin_vectores = sorted(ids_relacional - ids_vectorial)

                reparados = 0
                if reparar:
                    for uid in huerfanos:
                        reparados += 1 if self._vdb.eliminar_embeddings(uid) else 0
        except Exception as exc:  # noqa: BLE001
            return _traducir_excepcion(exc, "verificar la consistencia")

        consistente = not huerfanos and not sin_vectores
        if not consistente:
            logger.warning(
                "Desfase entre bases: %d vectores huérfanos, %d usuarios sin vectores "
                "(reparados: %d).",
                len(huerfanos),
                len(sin_vectores),
                reparados,
            )
        return _ok(
            "CONSISTENCIA_VERIFICADA",
            "Las bases de datos están sincronizadas."
            if consistente
            else "Se encontraron diferencias entre las bases de datos.",
            consistente=consistente,
            vectores_huerfanos=huerfanos,
            usuarios_sin_vectores=sin_vectores,
            reparados=reparados,
        )

    def _compensar_vectores(self, uid: str) -> None:
        """Elimina de Chroma los vectores de un usuario cuyo registro en SQLite falló."""
        try:
            eliminados = self._vdb.eliminar_embeddings(uid)
            logger.warning(
                "Compensación: se eliminaron %d vectores de %s tras fallar SQLite.",
                eliminados,
                uid,
            )
        except Exception:  # noqa: BLE001
            logger.critical(
                "No se pudieron eliminar los vectores huérfanos de %s. "
                "Ejecuta verificar_consistencia(reparar=True).",
                uid,
                exc_info=True,
            )


# ---------------------------------------------------------------------------
# Instancia compartida y funciones de módulo
# ---------------------------------------------------------------------------
_servicio_default: AsistenciaService | None = None
_servicio_lock = threading.Lock()


def get_servicio() -> AsistenciaService:
    global _servicio_default
    with _servicio_lock:
        if _servicio_default is None:
            _servicio_default = AsistenciaService()
        return _servicio_default


def reset_servicio() -> None:
    global _servicio_default
    with _servicio_lock:
        _servicio_default = None
    reset_default_database()
    reset_default_vector_database()


def _servicio_o_fallo() -> tuple[AsistenciaService | None, dict[str, Any] | None]:
    try:
        return get_servicio(), None
    except Exception as exc:  # noqa: BLE001
        logger.exception("No se pudieron inicializar las bases de datos.")
        return None, _error(
            "ERROR_INICIALIZACION",
            "No se pudo iniciar el sistema de bases de datos. Contacta al administrador.",
            f"{type(exc).__name__}: {exc}",
        )


def registrar_nuevo_usuario(
    nombre: str,
    rol: RolUsuario | str,
    embeddings: EmbeddingsRegistro,
    id_proyecto: str | None = None,
) -> dict[str, Any]:
    servicio, fallo = _servicio_o_fallo()
    if servicio is None:
        return fallo  # type: ignore[return-value]
    return servicio.registrar_nuevo_usuario(nombre, rol, embeddings, id_proyecto=id_proyecto)


def registrar_acceso(embedding: ArrayLike, tipo_acceso: TipoAcceso | str) -> dict[str, Any]:
    servicio, fallo = _servicio_o_fallo()
    if servicio is None:
        return fallo  # type: ignore[return-value]
    return servicio.registrar_acceso(embedding, tipo_acceso)


def eliminar_usuario(id_usuario: str) -> dict[str, Any]:
    servicio, fallo = _servicio_o_fallo()
    if servicio is None:
        return fallo  # type: ignore[return-value]
    return servicio.eliminar_usuario(id_usuario)


def obtener_registros_del_dia(
    fecha: date | datetime | str | None = None, *, mas_recientes_primero: bool = False
) -> dict[str, Any]:
    servicio, fallo = _servicio_o_fallo()
    if servicio is None:
        return fallo  # type: ignore[return-value]
    return servicio.obtener_registros_del_dia(
        fecha, mas_recientes_primero=mas_recientes_primero
    )


def verificar_consistencia(*, reparar: bool = False) -> dict[str, Any]:
    servicio, fallo = _servicio_o_fallo()
    if servicio is None:
        return fallo  # type: ignore[return-value]
    return servicio.verificar_consistencia(reparar=reparar)


def crear_proyecto(nombre: str) -> dict[str, Any]:
    servicio, fallo = _servicio_o_fallo()
    if servicio is None:
        return fallo  # type: ignore[return-value]
    return servicio.crear_proyecto(nombre)


def obtener_proyectos() -> dict[str, Any]:
    servicio, fallo = _servicio_o_fallo()
    if servicio is None:
        return fallo  # type: ignore[return-value]
    return servicio.obtener_proyectos()


def asignar_proyecto_usuario(id_usuario: str, id_proyecto: str | None) -> dict[str, Any]:
    servicio, fallo = _servicio_o_fallo()
    if servicio is None:
        return fallo  # type: ignore[return-value]
    return servicio.asignar_proyecto_usuario(id_usuario, id_proyecto)


def obtener_reporte_tiempos(
    fecha_inicio: date | datetime | str,
    fecha_fin: date | datetime | str,
) -> dict[str, Any]:
    servicio, fallo = _servicio_o_fallo()
    if servicio is None:
        return fallo  # type: ignore[return-value]
    return servicio.obtener_reporte_tiempos(fecha_inicio, fecha_fin)