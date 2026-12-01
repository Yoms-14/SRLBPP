"""
service.py
==========
API de lógica de negocio del Módulo 2: une SQLite (relacional) y ChromaDB (vectorial)
y es el **único punto de entrada** que deben usar el Dev 1 y el Dev 3.

Funciones públicas (a nivel de módulo)::

    registrar_nuevo_usuario(nombre, rol, embeddings) -> dict
    registrar_acceso(embedding, tipo_acceso)         -> dict
    obtener_registros_del_dia(fecha=None)            -> dict
    eliminar_usuario(id_usuario)                     -> dict
    verificar_consistencia(reparar=False)            -> dict

Contrato de respuesta (pensado para la GUI)
-------------------------------------------
Ninguna función pública lanza excepciones: siempre devuelven un diccionario con las
claves ``ok`` (bool), ``codigo`` (str estable para decidir qué mostrar) y ``mensaje``
(texto listo para mostrar al usuario). Las respuestas de error añaden ``detalle``
(texto técnico, sólo para depuración/log; no es para mostrar al usuario).

    Código                  ok     Cuándo
    ----------------------  -----  ---------------------------------------------------
    USUARIO_REGISTRADO      True   Usuario y sus 5 embeddings guardados.
    ACCESO_REGISTRADO       True   Entrada/Salida guardada en la bitácora.
    USUARIO_ELIMINADO       True   Usuario, logs y vectores eliminados.
    REGISTROS_OBTENIDOS     True   Bitácora de un día (la lista puede venir vacía).
    CONSISTENCIA_VERIFICADA True   Resultado de ``verificar_consistencia``.
    DATOS_INVALIDOS         False  Nombre/rol/tipo/embeddings inválidos (no se escribió nada).
    ROSTRO_DESCONOCIDO      False  La mejor coincidencia no alcanzó el umbral.
    USUARIO_NO_ENCONTRADO   False  El UUID no existe en la base relacional.
    INCONSISTENCIA_DATOS    False  Hay vectores de un usuario que no existe en SQLite.
    ERROR_BASE_RELACIONAL   False  Falló SQLite.
    ERROR_BASE_VECTORIAL    False  Falló ChromaDB (incluye dimensión de embedding incorrecta).
    ERROR_INICIALIZACION    False  No se pudieron abrir las bases de datos.
    ERROR_INTERNO           False  Error inesperado (queda registrado con traceback en el log).

Consistencia entre bases (no existe una transacción compartida)
---------------------------------------------------------------
* Registro: se abre la transacción de SQLite, se hace el INSERT del usuario (sin commit),
  se guardan los vectores en Chroma y recién entonces se hace commit. Si Chroma falla,
  SQLite hace rollback y el usuario nunca llega a existir. Si el commit fallara después
  de guardar en Chroma, se eliminan los vectores recién guardados (compensación).
* Borrado: mismo patrón (DELETE en transacción abierta -> borrar vectores -> commit).
* Si el proceso se cortara justo entre los dos pasos, puede quedar un desfase mínimo;
  ``verificar_consistencia()`` lo detecta y ``reparar=True`` elimina vectores huérfanos.

Ejemplo (Dev 3, desde un hilo secundario)::

    from database_module import service

    r = service.registrar_acceso(embedding, "Entrada")
    if r["ok"]:
        mostrar_alerta(r["mensaje"])   # "Entrada registrada: Ana Pérez - Alumno - 08:30 AM"
    else:
        mostrar_error(r["mensaje"])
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
from sqlalchemy.exc import SQLAlchemyError

from .models import Log, RolUsuario, TipoAcceso, Usuario, generar_uuid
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
]

logger = logging.getLogger(__name__)

EmbeddingsRegistro = Mapping[PoseFacial | str, ArrayLike] | Sequence[ArrayLike] | np.ndarray
"""Matriz (5, D) en el orden frente, izquierda, derecha, arriba, abajo; o dict {pose: vector}."""

_MSG_ERROR_RELACIONAL = (
    "Ocurrió un problema con la base de datos de usuarios. "
    "Intenta de nuevo o contacta al administrador."
)
_MSG_ERROR_VECTORIAL = (
    "Ocurrió un problema con la base de datos de rostros. "
    "Intenta de nuevo o contacta al administrador."
)
_MSG_ERROR_INTERNO = "Ocurrió un error inesperado. Intenta de nuevo o contacta al administrador."


# ---------------------------------------------------------------------------
# Utilidades de respuesta
# ---------------------------------------------------------------------------
def _ok(codigo: str, mensaje: str, **datos: Any) -> dict[str, Any]:
    """Construye una respuesta exitosa."""
    return {"ok": True, "codigo": codigo, "mensaje": mensaje, **datos}


def _error(
    codigo: str, mensaje: str, detalle: str | None = None, **datos: Any
) -> dict[str, Any]:
    """Construye una respuesta de error con las mismas claves base que las exitosas."""
    return {"ok": False, "codigo": codigo, "mensaje": mensaje, "detalle": detalle, **datos}


def _traducir_excepcion(exc: Exception, accion: str) -> dict[str, Any]:
    """Convierte una excepción en una respuesta de error limpia y registra la causa.

    Args:
        exc: Excepción capturada.
        accion: Descripción breve de lo que se intentaba (para el log).
    """
    detalle = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, ValueError):
        # Los ValueError de los módulos hijos son mensajes de validación aptos para mostrar.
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
    """Hora en formato ``08:30 AM`` independiente del idioma/configuración regional de Windows."""
    hora12 = momento.hour % 12 or 12
    sufijo = "AM" if momento.hour < 12 else "PM"
    return f"{hora12:02d}:{momento.minute:02d} {sufijo}"


def _resolver_fecha(fecha: date | datetime | str | None) -> date:
    """Normaliza el parámetro ``fecha`` a un ``date``.

    Args:
        fecha: ``None`` (hoy, hora local), ``date``, ``datetime`` (se usa su día) o
            texto ISO ``"AAAA-MM-DD"``.

    Raises:
        ValueError: Si el texto no es una fecha válida o el tipo no es soportado.
    """
    if fecha is None:
        return datetime.now().date()
    if isinstance(fecha, datetime):  # antes que date: datetime es subclase de date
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


# ---------------------------------------------------------------------------
# Servicio
# ---------------------------------------------------------------------------
class AsistenciaService:
    """Lógica de negocio que coordina SQLite y ChromaDB.

    Es seguro usarlo desde varios hilos. Admite inyección de dependencias para
    pruebas; sin argumentos usa las instancias compartidas de cada base.

    Args:
        relational_db: Base relacional. ``None`` usa ``get_database()``.
        vector_db: Base vectorial. ``None`` usa ``get_vector_database()``.
        umbral_similitud: Umbral (0-1) para reconocer rostros. ``None`` usa el de la
            base vectorial.

    Raises:
        RelationalDBError, VectorDBError: Si no se pueden abrir las bases de datos
            (sólo al construir; los métodos públicos nunca lanzan).
    """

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
        # Serializa las operaciones que modifican usuarios+vectores a la vez, para que
        # una verificación de consistencia no confunda un registro en curso con un huérfano.
        self._lock_usuarios = threading.RLock()

    # -- Registro de usuario ------------------------------------------------
    def registrar_nuevo_usuario(
        self,
        nombre: str,
        rol: RolUsuario | str,
        embeddings: EmbeddingsRegistro,
    ) -> dict[str, Any]:
        """Registra un usuario nuevo en SQLite y sus 5 embeddings en ChromaDB.

        Todo o nada: si falla cualquiera de las dos bases, no queda rastro del usuario.

        Args:
            nombre: Nombre completo (se normalizan los espacios).
            rol: ``RolUsuario`` o su texto ("Alumno", "Prestador de servicio"...).
            embeddings: Matriz ``(5, D)`` en el orden frente, izquierda, derecha,
                arriba, abajo; o dict ``{pose: vector}``.

        Returns:
            dict: En éxito ``{"ok": True, "codigo": "USUARIO_REGISTRADO", "mensaje": ...,
            "usuario": {"id", "nombre_completo", "rol"}}``. En error ver el contrato
            en la documentación del módulo.
        """
        uid = generar_uuid()

        # 1) Validación previa: nada se escribe si nombre o rol son inválidos.
        try:
            usuario = Usuario(id=uid, nombre_completo=nombre, rol=rol)
        except ValueError as exc:
            return _traducir_excepcion(exc, "validar el registro de usuario")

        vectores_guardados = False
        try:
            with self._lock_usuarios:
                with self._rdb.session_scope() as session:
                    # 2) INSERT dentro de una transacción abierta (todavía sin commit).
                    session.add(usuario)
                    session.flush()
                    # 3) Si Chroma falla (o los embeddings son inválidos) se lanza una
                    #    excepción -> session_scope hace rollback y el usuario no existe.
                    self._vdb.guardar_embeddings(uid, embeddings)
                    vectores_guardados = True
                    datos_usuario = usuario.to_dict()
                # 4) Al salir del bloque se hace commit.
        except Exception as exc:  # noqa: BLE001 - se clasifica en _traducir_excepcion.
            if vectores_guardados:
                # Chroma ya tenía los vectores pero SQLite falló en el commit: compensar.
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
        """Identifica al usuario por su rostro y registra una entrada o salida.

        Args:
            embedding: Vector de la foto tomada en la entrada/salida.
            tipo_acceso: ``TipoAcceso`` o su texto ("Entrada"/"Salida").
            fecha_hora: Sólo para pruebas; por defecto se usa la hora local actual.

        Returns:
            dict: En éxito ``{"ok": True, "codigo": "ACCESO_REGISTRADO", "mensaje":
            "Entrada registrada: Ana Pérez - Alumno - 08:30 AM", "usuario": {...},
            "registro": {"id_registro", "id_usuario", "tipo", "fecha_hora", "hora"},
            "similitud": float}``. Si el rostro no supera el umbral:
            ``codigo == "ROSTRO_DESCONOCIDO"`` y no se escribe nada en la bitácora.
        """
        # 1) Validar el tipo y buscar el rostro (aún sin tocar SQLite).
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

        # 2) Registrar en la bitácora.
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
                    session.flush()  # asigna id_registro dentro de la transacción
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
            # Hay vectores en Chroma de un usuario que ya no existe en SQLite.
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
        """Elimina un usuario de SQLite (y sus logs) y todos sus vectores de ChromaDB.

        Args:
            id_usuario: UUID del usuario.

        Returns:
            dict: ``USUARIO_ELIMINADO`` con ``vectores_eliminados``; o
            ``USUARIO_NO_ENCONTRADO`` (en ese caso también se purgan vectores huérfanos
            que pudiera haber con ese UUID).
        """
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
                        session.delete(usuario)  # los logs se eliminan en cascada
                        session.flush()
                    # Chroma antes del commit: si falla, SQLite hace rollback.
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
        """Devuelve los accesos de un día, listos para llenar la tabla de la GUI.

        Cada registro ya incluye el nombre y el rol del usuario, así que el Dev 3 no
        necesita consultar nada más ni usar SQLAlchemy. Un día sin movimientos NO es un
        error: devuelve ``ok=True`` con ``registros=[]``.

        Args:
            fecha: ``None`` (hoy, hora local), ``date``, ``datetime`` (se usa su día) o
                texto ``"AAAA-MM-DD"``.
            mas_recientes_primero: Si es ``True`` ordena del más nuevo al más antiguo;
                por defecto es cronológico (el más antiguo primero).

        Returns:
            dict: ``{"ok": True, "codigo": "REGISTROS_OBTENIDOS", "mensaje": "3 registros
            el 22/11/2026.", "fecha": "2026-11-22", "total": 3, "registros": [...]}`` donde
            cada elemento es ``{"id_registro", "id_usuario", "nombre_completo", "rol",
            "tipo", "fecha_hora" (ISO), "hora" ("08:30 AM")}``. Con una fecha inválida:
            ``codigo == "DATOS_INVALIDOS"``.
        """
        try:
            dia = _resolver_fecha(fecha)
            inicio = datetime.combine(dia, datetime.min.time())
            fin = inicio + timedelta(days=1)
            orden = (
                (Log.fecha_hora.desc(), Log.id_registro.desc())
                if mas_recientes_primero
                else (Log.fecha_hora.asc(), Log.id_registro.asc())
            )
            # Rango [inicio, fin): aprovecha el índice de fecha_hora (no usar func.date()).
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

    # -- Auditoría de consistencia ------------------------------------------
    def verificar_consistencia(self, *, reparar: bool = False) -> dict[str, Any]:
        """Compara los usuarios de SQLite con los de ChromaDB.

        Args:
            reparar: Si es ``True``, elimina los vectores huérfanos (de usuarios que
                no existen en SQLite). Los usuarios sin vectores NO se tocan: deben
                volver a registrarse o eliminarse manualmente.

        Returns:
            dict: ``CONSISTENCIA_VERIFICADA`` con ``consistente`` (bool),
            ``vectores_huerfanos`` (UUIDs en Chroma sin usuario), ``usuarios_sin_vectores``
            (UUIDs en SQLite sin vectores) y ``reparados`` (cantidad de huérfanos eliminados).
        """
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

    # -- Internos -----------------------------------------------------------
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
# Instancia compartida y funciones de módulo (API para Dev 1 y Dev 3)
# ---------------------------------------------------------------------------
_servicio_default: AsistenciaService | None = None
_servicio_lock = threading.Lock()


def get_servicio() -> AsistenciaService:
    """Devuelve el servicio compartido (lo crea en la primera llamada, seguro entre hilos).

    Raises:
        RelationalDBError, VectorDBError: Si no se pueden abrir las bases de datos.
    """
    global _servicio_default
    with _servicio_lock:
        if _servicio_default is None:
            _servicio_default = AsistenciaService()
        return _servicio_default


def reset_servicio() -> None:
    """Cierra y descarta el servicio y las bases compartidas (pruebas o cierre de la app)."""
    global _servicio_default
    with _servicio_lock:
        _servicio_default = None
    reset_default_database()
    reset_default_vector_database()


def _servicio_o_fallo() -> tuple[AsistenciaService | None, dict[str, Any] | None]:
    """Obtiene el servicio compartido o, si no se puede, una respuesta de error lista."""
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
    nombre: str, rol: RolUsuario | str, embeddings: EmbeddingsRegistro
) -> dict[str, Any]:
    """Registra un usuario nuevo con sus 5 embeddings. Ver ``AsistenciaService``."""
    servicio, fallo = _servicio_o_fallo()
    if servicio is None:
        return fallo  # type: ignore[return-value]
    return servicio.registrar_nuevo_usuario(nombre, rol, embeddings)


def registrar_acceso(embedding: ArrayLike, tipo_acceso: TipoAcceso | str) -> dict[str, Any]:
    """Reconoce el rostro y registra una entrada o salida. Ver ``AsistenciaService``."""
    servicio, fallo = _servicio_o_fallo()
    if servicio is None:
        return fallo  # type: ignore[return-value]
    return servicio.registrar_acceso(embedding, tipo_acceso)


def eliminar_usuario(id_usuario: str) -> dict[str, Any]:
    """Elimina un usuario de ambas bases. Ver ``AsistenciaService``."""
    servicio, fallo = _servicio_o_fallo()
    if servicio is None:
        return fallo  # type: ignore[return-value]
    return servicio.eliminar_usuario(id_usuario)


def obtener_registros_del_dia(
    fecha: date | datetime | str | None = None, *, mas_recientes_primero: bool = False
) -> dict[str, Any]:
    """Bitácora de un día (hoy por defecto) para la tabla de la GUI. Ver ``AsistenciaService``."""
    servicio, fallo = _servicio_o_fallo()
    if servicio is None:
        return fallo  # type: ignore[return-value]
    return servicio.obtener_registros_del_dia(
        fecha, mas_recientes_primero=mas_recientes_primero
    )


def verificar_consistencia(*, reparar: bool = False) -> dict[str, Any]:
    """Audita que SQLite y ChromaDB estén sincronizadas. Ver ``AsistenciaService``."""
    servicio, fallo = _servicio_o_fallo()
    if servicio is None:
        return fallo  # type: ignore[return-value]
    return servicio.verificar_consistencia(reparar=reparar)