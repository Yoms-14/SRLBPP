"""
service.py
==========
Capa de servicios del Módulo 2 (Persistencia Relacional SQLite + Vectorial ChromaDB).
Orquesta el registro de usuarios, proyectos, control de entradas/salidas,
cálculo de tiempos y auditoría de consistencia entre ambas bases de datos.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time, timedelta
from typing import Any

from numpy.typing import ArrayLike
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

import database_module.relational_db as _rdb_mod
from database_module.models import Log, Proyecto, RolUsuario, TipoAcceso, Usuario
from database_module.relational_db import RelationalDatabase
from database_module.vector_db import (
    PoseFacial,
    VectorDBError,
    VectorDatabase,
    get_vector_database,
    reset_default_vector_database,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers de respuesta uniforme
# ---------------------------------------------------------------------------
def _ok(codigo: str, mensaje: str, **datos: Any) -> dict[str, Any]:
    return {"ok": True, "codigo": codigo, "mensaje": mensaje, **datos}


def _error(codigo: str, mensaje: str, **datos: Any) -> dict[str, Any]:
    return {"ok": False, "codigo": codigo, "mensaje": mensaje, **datos}


def _formatear_hora(dt: datetime) -> str:
    return dt.strftime("%H:%M:%S")


def _traducir_excepcion(exc: Exception, accion: str) -> dict[str, Any]:
    logger.exception("Error al %s", accion)
    if isinstance(exc, IntegrityError):
        return _error("INTEGRIDAD_BD", f"Conflicto de datos en la base de datos al {accion}.")
    if isinstance(exc, (SQLAlchemyError, VectorDBError)):
        return _error("ERROR_BD", f"Error de almacenamiento al {accion}: {exc}")
    if isinstance(exc, ValueError):
        return _error("DATOS_INVALIDOS", str(exc))
    return _error("ERROR_INTERNO", f"Error inesperado al {accion}: {exc}")


_fallback_rdb: RelationalDatabase | None = None


def _get_default_rdb() -> RelationalDatabase:
    global _fallback_rdb
    getter = getattr(_rdb_mod, "get_relational_database", None) or getattr(
        _rdb_mod, "get_database", None
    )
    if callable(getter):
        return getter()
    if _fallback_rdb is None:
        _fallback_rdb = RelationalDatabase()
    return _fallback_rdb


def _reset_default_rdb() -> None:
    global _fallback_rdb
    resetter = getattr(_rdb_mod, "reset_default_relational_database", None) or getattr(
        _rdb_mod, "reset_default_database", None
    )
    if callable(resetter):
        resetter()
    if _fallback_rdb is not None:
        cerrar = getattr(_fallback_rdb, "close", None) or getattr(_fallback_rdb, "dispose", None)
        if callable(cerrar):
            cerrar()
        _fallback_rdb = None


# ---------------------------------------------------------------------------
# Servicio principal de Asistencia
# ---------------------------------------------------------------------------
class ServicioAsistencia:
    def __init__(
        self,
        rdb: RelationalDatabase | None = None,
        vdb: VectorDatabase | None = None,
    ) -> None:
        self._rdb = rdb or _get_default_rdb()
        self._vdb = vdb or get_vector_database()
        self._lock = threading.RLock()

    # -----------------------------------------------------------------------
    # 1. Auditoría de consistencia SQLite <-> ChromaDB
    # -----------------------------------------------------------------------
    def verificar_consistencia(self, reparar: bool = True) -> dict[str, Any]:
        with self._lock:
            try:
                with self._rdb.session_scope() as session:
                    usuarios_sql = session.scalars(select(Usuario)).all()
                    ids_sql = {u.id for u in usuarios_sql}
                    ids_chroma = self._vdb.listar_ids_usuarios()

                    huerfanos_chroma = ids_chroma - ids_sql
                    incompletos_sql: list[str] = []

                    for u in usuarios_sql:
                        if self._vdb.contar_vectores(u.id) == 0:
                            incompletos_sql.append(u.id)

                    if reparar:
                        for uid in huerfanos_chroma:
                            self._vdb.eliminar_embeddings(uid)
                        for uid in incompletos_sql:
                            obj = session.get(Usuario, uid)
                            if obj is not None:
                                session.delete(obj)

                return _ok(
                    "CONSISTENCIA_VERIFICADA",
                    "Auditoría completada.",
                    huerfanos_chroma=list(huerfanos_chroma),
                    incompletos_sql=incompletos_sql,
                    reparado=reparar,
                )
            except Exception as exc:  # noqa: BLE001
                return _traducir_excepcion(exc, "verificar consistencia")

    # -----------------------------------------------------------------------
    # 2. Gestión de Proyectos
    # -----------------------------------------------------------------------
    def crear_proyecto(self, nombre: str, descripcion: str | None = None) -> dict[str, Any]:
        nombre_limpio = (nombre or "").strip()
        if not nombre_limpio:
            return _error("NOMBRE_VACIO", "El nombre del proyecto no puede estar vacío.")

        with self._lock:
            try:
                with self._rdb.session_scope() as session:
                    existente = session.scalars(
                        select(Proyecto).where(Proyecto.nombre == nombre_limpio)
                    ).first()
                    if existente is not None:
                        return _error(
                            "PROYECTO_DUPLICADO",
                            f"Ya existe un proyecto llamado '{nombre_limpio}'.",
                        )

                    proyecto = Proyecto(nombre=nombre_limpio)
                    session.add(proyecto)
                    session.flush()
                    return _ok(
                        "PROYECTO_CREADO",
                        f"Proyecto '{proyecto.nombre}' registrado correctamente.",
                        proyecto=proyecto.to_dict(),
                    )
            except Exception as exc:  # noqa: BLE001
                return _traducir_excepcion(exc, "crear el proyecto")

    def eliminar_proyecto(self, id_proyecto: str) -> dict[str, Any]:
        with self._lock:
            try:
                with self._rdb.session_scope() as session:
                    proyecto = session.get(Proyecto, id_proyecto)
                    if proyecto is None:
                        return _error("PROYECTO_NO_EXISTE", "El proyecto no existe.")
                    nombre = proyecto.nombre
                    session.delete(proyecto)
                    session.flush()
                    return _ok(
                        "PROYECTO_ELIMINADO",
                        f"Proyecto '{nombre}' eliminado correctamente.",
                    )
            except Exception as exc:  # noqa: BLE001
                return _traducir_excepcion(exc, "eliminar el proyecto")

    def obtener_proyectos(self) -> dict[str, Any]:
        try:
            with self._rdb.session_scope() as session:
                proyectos = session.scalars(
                    select(Proyecto).order_by(Proyecto.nombre.asc())
                ).all()
                return _ok(
                    "PROYECTOS_LISTADOS",
                    f"{len(proyectos)} proyectos encontrados.",
                    proyectos=[p.to_dict() for p in proyectos],
                )
        except Exception as exc:  # noqa: BLE001
            return _traducir_excepcion(exc, "obtener los proyectos")

    # -----------------------------------------------------------------------
    # 3. Registro de Usuarios (Alta Biométrica)
    # -----------------------------------------------------------------------
    def registrar_nuevo_usuario(
        self,
        nombre: str,
        rol: RolUsuario | str,
        embeddings: Mapping[PoseFacial | str, ArrayLike] | Sequence[ArrayLike],
        id_proyecto: str | None = None,
    ) -> dict[str, Any]:
        nombre_limpio = " ".join((nombre or "").split())
        if not nombre_limpio:
            return _error("NOMBRE_VACIO", "El nombre completo es obligatorio.")

        try:
            rol_enum = rol if isinstance(rol, RolUsuario) else RolUsuario.desde_texto(rol)
        except ValueError as exc:
            return _error("ROL_INVALIDO", str(exc))

        nuevo_id = str(uuid.uuid4())
        with self._lock:
            try:
                with self._rdb.session_scope() as session:
                    # 1. Verificar que no exista un usuario con el mismo nombre
                    usuario_mismo_nombre = session.scalars(
                        select(Usuario).where(
                            func.lower(Usuario.nombre_completo) == nombre_limpio.casefold()
                        )
                    ).first()
                    if usuario_mismo_nombre is not None:
                        return _error(
                            "USUARIO_DUPLICADO",
                            f"El usuario '{usuario_mismo_nombre.nombre_completo}' ya está registrado.",
                        )

                    # 2. Verificar que el rostro no coincida con ningún usuario existente
                    vectores_a_verificar = (
                        list(embeddings.values())
                        if isinstance(embeddings, Mapping)
                        else list(embeddings)
                    )
                    for vec in vectores_a_verificar:
                        busqueda = self._vdb.buscar_vecino_mas_cercano(vec)
                        if busqueda.reconocido and busqueda.id_usuario:
                            duplicado = session.get(Usuario, busqueda.id_usuario)
                            nombre_dup = (
                                duplicado.nombre_completo
                                if duplicado is not None
                                else busqueda.id_usuario
                            )
                            return _error(
                                "ROSTRO_DUPLICADO",
                                f"Este rostro ya está registrado a nombre de '{nombre_dup}' "
                                f"(similitud: {busqueda.similitud:.2f}).",
                            )
            except Exception as exc:  # noqa: BLE001
                return _traducir_excepcion(exc, "verificar duplicados de usuario")

            try:
                # 3. Validar y guardar los vectores en ChromaDB
                self._vdb.guardar_embeddings(nuevo_id, embeddings, reemplazar=True)
            except Exception as exc:  # noqa: BLE001
                return _traducir_excepcion(exc, "guardar los vectores faciales")

            try:
                with self._rdb.session_scope() as session:
                    proyecto_valido = None
                    if id_proyecto:
                        proyecto_valido = session.get(Proyecto, id_proyecto)
                        if proyecto_valido is None:
                            self._vdb.eliminar_embeddings(nuevo_id)
                            return _error("PROYECTO_NO_EXISTE", "El proyecto seleccionado no existe.")

                    usuario = Usuario(
                        id=nuevo_id,
                        nombre_completo=nombre_limpio,
                        rol=rol_enum,
                        id_proyecto=proyecto_valido.id if proyecto_valido else None,
                    )
                    session.add(usuario)
                    session.flush()
                    return _ok(
                        "USUARIO_REGISTRADO",
                        f"Usuario '{usuario.nombre_completo}' registrado con éxito.",
                        usuario=usuario.to_dict(),
                    )
            except Exception as exc:  # noqa: BLE001
                # Rollback manual en ChromaDB si falla SQLite
                self._vdb.eliminar_embeddings(nuevo_id)
                return _traducir_excepcion(exc, "registrar el usuario en SQLite")

    def obtener_usuarios(self) -> dict[str, Any]:
        try:
            with self._rdb.session_scope() as session:
                usuarios = session.scalars(
                    select(Usuario).order_by(Usuario.nombre_completo.asc())
                ).all()
                return _ok(
                    "USUARIOS_LISTADOS",
                    f"{len(usuarios)} usuarios registrados.",
                    usuarios=[u.to_dict() for u in usuarios],
                )
        except Exception as exc:  # noqa: BLE001
            return _traducir_excepcion(exc, "listar los usuarios")

    def actualizar_usuario(
        self,
        id_usuario: str,
        *,
        rol: RolUsuario | str | None = None,
        id_proyecto: str | None = ...,  # type: ignore[assignment]
    ) -> dict[str, Any]:
        with self._lock:
            try:
                with self._rdb.session_scope() as session:
                    usuario = session.get(Usuario, id_usuario)
                    if usuario is None:
                        return _error("USUARIO_NO_EXISTE", "El usuario no existe.")

                    if rol is not None:
                        usuario.rol = (
                            rol if isinstance(rol, RolUsuario) else RolUsuario.desde_texto(rol)
                        )
                    if id_proyecto is not ...:
                        usuario.id_proyecto = id_proyecto or None

                    session.flush()
                    return _ok(
                        "USUARIO_ACTUALIZADO",
                        f"Datos de '{usuario.nombre_completo}' actualizados.",
                        usuario=usuario.to_dict(),
                    )
            except Exception as exc:  # noqa: BLE001
                return _traducir_excepcion(exc, "actualizar el usuario")

    def eliminar_usuario(self, id_usuario: str) -> dict[str, Any]:
        with self._lock:
            try:
                with self._rdb.session_scope() as session:
                    usuario = session.get(Usuario, id_usuario)
                    if usuario is None:
                        return _error("USUARIO_NO_EXISTE", "El usuario no existe.")
                    nombre = usuario.nombre_completo
                    session.delete(usuario)

                self._vdb.eliminar_embeddings(id_usuario)
                return _ok(
                    "USUARIO_ELIMINADO",
                    f"Usuario '{nombre}' eliminado de todo el sistema.",
                )
            except Exception as exc:  # noqa: BLE001
                return _traducir_excepcion(exc, "eliminar el usuario")

    # -----------------------------------------------------------------------
    # 4. Control de Acceso (Entrada / Salida sin duplicados consecutivos)
    # -----------------------------------------------------------------------
    def registrar_acceso(
        self,
        embedding: ArrayLike,
        tipo_acceso: TipoAcceso | str,
        fecha_hora: datetime | None = None,
    ) -> dict[str, Any]:
        try:
            tipo = (
                tipo_acceso
                if isinstance(tipo_acceso, TipoAcceso)
                else TipoAcceso.desde_texto(tipo_acceso)
            )
        except ValueError as exc:
            return _error("TIPO_ACCESO_INVALIDO", str(exc))

        with self._lock:
            try:
                busqueda = self._vdb.buscar_vecino_mas_cercano(embedding)
            except Exception as exc:  # noqa: BLE001
                return _traducir_excepcion(exc, "buscar identidad facial")

            if not busqueda.reconocido or not busqueda.id_usuario:
                return _error(
                    "ROSTRO_NO_RECONOCIDO",
                    f"Rostro no reconocido (similitud: {busqueda.similitud:.2f} < {busqueda.umbral:.2f}).",
                    similitud=busqueda.similitud,
                )

            respuesta: dict[str, Any] | None = None
            try:
                with self._rdb.session_scope() as session:
                    usuario = session.get(Usuario, busqueda.id_usuario)
                    if usuario is None:
                        return _error(
                            "USUARIO_INCONSISTENTE",
                            "El vector facial existe pero el usuario fue eliminado de SQLite.",
                        )

                    # Consultar el último movimiento registrado del usuario
                    ultimo_log = session.scalars(
                        select(Log)
                        .where(Log.id_usuario == usuario.id)
                        .order_by(Log.fecha_hora.desc(), Log.id_registro.desc())
                        .limit(1)
                    ).first()

                    if ultimo_log is None and tipo == TipoAcceso.SALIDA:
                        return _error(
                            "SALIDA_SIN_ENTRADA",
                            f"{usuario.nombre_completo} no tiene una Entrada previa registrada.",
                            usuario=usuario.to_dict(),
                        )

                    if ultimo_log is not None and ultimo_log.tipo == tipo:
                        if tipo == TipoAcceso.ENTRADA:
                            return _error(
                                "ACCESO_DUPLICADO",
                                f"{usuario.nombre_completo} ya registró su Entrada. Debe registrar su Salida primero.",
                                usuario=usuario.to_dict(),
                            )
                        return _error(
                            "ACCESO_DUPLICADO",
                            f"{usuario.nombre_completo} ya registró su Salida. Debe registrar una Entrada primero.",
                            usuario=usuario.to_dict(),
                        )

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

            return respuesta or _error("ERROR_DESCONOCIDO", "No se pudo completar el registro.")

    # -----------------------------------------------------------------------
    # 5. Consultas de Bitácora y Reporte de Tiempos
    # -----------------------------------------------------------------------
    def obtener_registros_del_dia(
        self,
        fecha: date | str | None = None,
        mas_recientes_primero: bool = True,
    ) -> dict[str, Any]:
        try:
            if fecha is None:
                dia = date.today()
            elif isinstance(fecha, str):
                dia = date.fromisoformat(fecha.strip())
            else:
                dia = fecha

            inicio = datetime.combine(dia, time.min)
            fin = datetime.combine(dia, time.max)

            orden = (
                (Log.fecha_hora.desc(), Log.id_registro.desc())
                if mas_recientes_primero
                else (Log.fecha_hora.asc(), Log.id_registro.asc())
            )

            with self._rdb.session_scope() as session:
                logs = session.scalars(
                    select(Log)
                    .where(Log.fecha_hora >= inicio, Log.fecha_hora <= fin)
                    .order_by(*orden)
                ).all()

                salida = []
                for lg in logs:
                    u = lg.usuario
                    salida.append(
                        {
                            "id_registro": lg.id_registro,
                            "id_usuario": lg.id_usuario,
                            "nombre_completo": u.nombre_completo if u else "Desconocido",
                            "rol": u.rol.value if u else "-",
                            "tipo": lg.tipo.value,
                            "fecha_hora": lg.fecha_hora.isoformat(),
                            "hora": _formatear_hora(lg.fecha_hora),
                        }
                    )

                return _ok(
                    "BITACORA_OBTENIDA",
                    f"{len(salida)} registros encontrados para {dia.isoformat()}.",
                    fecha=dia.isoformat(),
                    registros=salida,
                )
        except Exception as exc:  # noqa: BLE001
            return _traducir_excepcion(exc, "consultar la bitácora diaria")

    def calcular_tiempos(
        self,
        fecha_inicio: date | str,
        fecha_fin: date | str,
    ) -> dict[str, Any]:
        try:
            d_ini = (
                date.fromisoformat(fecha_inicio.strip())
                if isinstance(fecha_inicio, str)
                else fecha_inicio
            )
            d_fin = (
                date.fromisoformat(fecha_fin.strip())
                if isinstance(fecha_fin, str)
                else fecha_fin
            )
            if d_fin < d_ini:
                return _error(
                    "RANGO_INVALIDO",
                    "La fecha final no puede ser anterior a la fecha inicial.",
                )

            dt_ini = datetime.combine(d_ini, time.min)
            dt_fin = datetime.combine(d_fin, time.max)

            with self._rdb.session_scope() as session:
                usuarios = session.scalars(select(Usuario)).all()
                logs = session.scalars(
                    select(Log)
                    .where(Log.fecha_hora >= dt_ini, Log.fecha_hora <= dt_fin)
                    .order_by(Log.fecha_hora.asc(), Log.id_registro.asc())
                ).all()

                logs_por_usuario: dict[str, list[Log]] = defaultdict(list)
                for lg in logs:
                    logs_por_usuario[lg.id_usuario].append(lg)

                resumen = []
                for u in usuarios:
                    movimientos = logs_por_usuario.get(u.id, [])
                    entrada_abierta: datetime | None = None
                    duracion_total = timedelta()
                    sesiones_completas = 0

                    for mov in movimientos:
                        if mov.tipo == TipoAcceso.ENTRADA:
                            entrada_abierta = mov.fecha_hora
                        elif mov.tipo == TipoAcceso.SALIDA and entrada_abierta is not None:
                            if mov.fecha_hora >= entrada_abierta:
                                duracion_total += mov.fecha_hora - entrada_abierta
                                sesiones_completas += 1
                            entrada_abierta = None

                    total_segundos = int(duracion_total.total_seconds())
                    horas = total_segundos // 3600
                    minutos = (total_segundos % 3600) // 60

                    resumen.append(
                        {
                            "id_usuario": u.id,
                            "nombre_completo": u.nombre_completo,
                            "rol": u.rol.value,
                            "proyecto": u.proyecto.nombre if u.proyecto else "Sin asignar",
                            "sesiones_completas": sesiones_completas,
                            "segundos_totales": total_segundos,
                            "tiempo_formateado": f"{horas}h {minutos:02d}m",
                            "sesion_activa": entrada_abierta is not None,
                        }
                    )

                resumen.sort(key=lambda r: r["segundos_totales"], reverse=True)
                return _ok(
                    "TIEMPOS_CALCULADOS",
                    f"Reporte generado del {d_ini.isoformat()} al {d_fin.isoformat()}.",
                    reporte=resumen,
                )
        except Exception as exc:  # noqa: BLE001
            return _traducir_excepcion(exc, "calcular los tiempos de asistencia")


# ---------------------------------------------------------------------------
# Singleton y funciones fachada de nivel de módulo
# ---------------------------------------------------------------------------
_servicio_default: ServicioAsistencia | None = None
_servicio_lock = threading.Lock()


def get_servicio() -> ServicioAsistencia:
    global _servicio_default
    with _servicio_lock:
        if _servicio_default is None:
            _servicio_default = ServicioAsistencia()
        return _servicio_default


def reset_servicio() -> None:
    global _servicio_default
    with _servicio_lock:
        _servicio_default = None
    reset_default_vector_database()
    _reset_default_rdb()


def verificar_consistencia(reparar: bool = True) -> dict[str, Any]:
    return get_servicio().verificar_consistencia(reparar=reparar)


def crear_proyecto(nombre: str, descripcion: str | None = None) -> dict[str, Any]:
    return get_servicio().crear_proyecto(nombre=nombre, descripcion=descripcion)


def agregar_proyecto(nombre: str, descripcion: str | None = None) -> dict[str, Any]:
    return crear_proyecto(nombre=nombre, descripcion=descripcion)


def eliminar_proyecto(id_proyecto: str) -> dict[str, Any]:
    return get_servicio().eliminar_proyecto(id_proyecto=id_proyecto)


def obtener_proyectos() -> dict[str, Any]:
    return get_servicio().obtener_proyectos()


def registrar_nuevo_usuario(
    nombre: str,
    rol: RolUsuario | str,
    embeddings: Mapping[PoseFacial | str, ArrayLike] | Sequence[ArrayLike],
    id_proyecto: str | None = None,
) -> dict[str, Any]:
    return get_servicio().registrar_nuevo_usuario(
        nombre=nombre,
        rol=rol,
        embeddings=embeddings,
        id_proyecto=id_proyecto,
    )


def obtener_usuarios() -> dict[str, Any]:
    return get_servicio().obtener_usuarios()


def actualizar_usuario(
    id_usuario: str,
    *,
    rol: RolUsuario | str | None = None,
    id_proyecto: str | None = ...,  # type: ignore[assignment]
) -> dict[str, Any]:
    return get_servicio().actualizar_usuario(
        id_usuario=id_usuario, rol=rol, id_proyecto=id_proyecto
    )


def asignar_proyecto_usuario(id_usuario: str, id_proyecto: str | None) -> dict[str, Any]:
    return actualizar_usuario(id_usuario=id_usuario, id_proyecto=id_proyecto)


def cambiar_rol_usuario(id_usuario: str, rol: RolUsuario | str) -> dict[str, Any]:
    return actualizar_usuario(id_usuario=id_usuario, rol=rol)


def eliminar_usuario(id_usuario: str) -> dict[str, Any]:
    return get_servicio().eliminar_usuario(id_usuario=id_usuario)


def registrar_acceso(
    embedding: ArrayLike,
    tipo_acceso: TipoAcceso | str,
    fecha_hora: datetime | None = None,
) -> dict[str, Any]:
    return get_servicio().registrar_acceso(
        embedding=embedding,
        tipo_acceso=tipo_acceso,
        fecha_hora=fecha_hora,
    )


def obtener_registros_del_dia(
    fecha: date | str | None = None,
    mas_recientes_primero: bool = True,
) -> dict[str, Any]:
    return get_servicio().obtener_registros_del_dia(
        fecha=fecha, mas_recientes_primero=mas_recientes_primero
    )


def calcular_tiempos(
    fecha_inicio: date | str,
    fecha_fin: date | str,
) -> dict[str, Any]:
    return get_servicio().calcular_tiempos(
        fecha_inicio=fecha_inicio, fecha_fin=fecha_fin
    )


def obtener_reporte_tiempos(
    fecha_inicio: date | str,
    fecha_fin: date | str,
) -> dict[str, Any]:
    return calcular_tiempos(fecha_inicio=fecha_inicio, fecha_fin=fecha_fin)


# Alias de compatibilidad para database_module/__init__.py
AsistenciaService = ServicioAsistencia
get_asistencia_service = get_servicio
reset_asistencia_service = reset_servicio
listar_usuarios = obtener_usuarios
listar_proyectos = obtener_proyectos
consultar_bitacora_diaria = obtener_registros_del_dia