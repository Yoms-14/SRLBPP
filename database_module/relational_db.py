"""
relational_db.py
================
Gestión de la base de datos relacional (SQLite) del Módulo 2.

Responsabilidades:
    * Resolver la ruta del archivo ``.db`` (argumento > variable de entorno > ruta por defecto).
    * Crear el ``Engine`` de SQLAlchemy con la configuración necesaria para uso
      multihilo y 24/7 en Windows 11.
    * Aplicar en **cada conexión** los PRAGMAs de SQLite:
        - ``foreign_keys=ON``  -> SQLite NO aplica llaves foráneas por defecto.
        - ``journal_mode=WAL`` -> lectores y escritor concurrentes (la GUI lee mientras
          otro hilo registra accesos) y mayor resistencia ante cortes de energía.
        - ``synchronous=NORMAL`` -> combinación segura y rápida con WAL.
        - ``busy_timeout``     -> espera en lugar de fallar de inmediato con "database is locked".
    * Crear las tablas (``init_db``) y entregar sesiones (``session_scope``).

Uso típico (lo normal es que lo consuma ``service.py``)::

    from database_module.relational_db import get_database

    db = get_database()              # singleton seguro entre hilos; crea las tablas
    with db.session_scope() as s:    # commit/rollback/close automáticos
        s.add(Usuario(nombre_completo="Ana Pérez", rol=RolUsuario.ALUMNO))

Notas operativas:
    * No coloques el archivo ``.db`` dentro de una carpeta sincronizada con OneDrive/Dropbox
      ni en una unidad de red: WAL requiere memoria compartida local y puede corromperse.
    * En modo WAL aparecen junto al ``.db`` los archivos ``-wal`` y ``-shm``. Es normal;
      agrégalos al ``.gitignore`` junto con el ``.db``.
"""

import logging
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import URL, Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from .models import Base

__all__ = [
    "RelationalDBError",
    "RelationalDatabase",
    "get_database",
    "reset_default_database",
    "DB_PATH_ENV_VAR",
    "DEFAULT_DB_PATH",
]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuración por defecto
# ---------------------------------------------------------------------------
DB_PATH_ENV_VAR: str = "ASISTENCIA_DB_PATH"
"""Variable de entorno que permite sobrescribir la ruta del archivo .db."""

DEFAULT_DB_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "asistencia.db"
)
"""Ruta por defecto: ``<raíz del proyecto>/data/asistencia.db`` (independiente del cwd)."""

DEFAULT_BUSY_TIMEOUT_S: float = 30.0
_MEMORY_DB: str = ":memory:"


class RelationalDBError(Exception):
    """Error al inicializar, configurar o consultar la base de datos relacional."""


# ---------------------------------------------------------------------------
# Utilidades internas
# ---------------------------------------------------------------------------
def _resolver_ruta(db_path: str | Path | None) -> Path | None:
    """Determina la ruta final del archivo SQLite.

    Prioridad: argumento explícito > variable de entorno > ``DEFAULT_DB_PATH``.

    Args:
        db_path: Ruta indicada por el llamador, ``":memory:"`` o ``None``.

    Returns:
        Path | None: Ruta absoluta del archivo, o ``None`` si es base en memoria.

    Raises:
        RelationalDBError: Si la ruta apunta a un directorio.
    """
    candidato: str | Path | None = db_path or os.environ.get(DB_PATH_ENV_VAR)
    if candidato is None:
        ruta = DEFAULT_DB_PATH
    elif str(candidato) == _MEMORY_DB:
        return None
    else:
        ruta = Path(candidato).expanduser().resolve()

    if ruta.exists() and ruta.is_dir():
        raise RelationalDBError(f"La ruta de la base de datos es un directorio: {ruta}")
    return ruta


def _crear_engine(ruta: Path | None, *, echo: bool, timeout_s: float) -> Engine:
    """Crea el Engine y registra el listener que aplica los PRAGMAs por conexión."""
    if ruta is None:
        # Base en memoria (pruebas): una única conexión compartida entre hilos.
        engine = create_engine(
            URL.create("sqlite", database=_MEMORY_DB),
            echo=echo,
            poolclass=StaticPool,
            connect_args={"check_same_thread": False},
        )
    else:
        engine = create_engine(
            URL.create("sqlite", database=str(ruta)),
            echo=echo,
            connect_args={
                # Las conexiones del pool pueden usarse desde distintos hilos
                # (cámara, GUI, consultas). SQLAlchemy garantiza que una conexión
                # no se use en dos hilos a la vez.
                "check_same_thread": False,
                "timeout": timeout_s,
            },
        )

    busy_timeout_ms = int(timeout_s * 1000)

    @event.listens_for(engine, "connect")
    def _aplicar_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
        """Se ejecuta una vez por cada conexión física nueva del pool."""
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
            modo = cursor.execute("PRAGMA journal_mode=WAL").fetchone()
            cursor.execute("PRAGMA synchronous=NORMAL")

            # Verificación: foreign_keys es crítico para la integridad de datos.
            fk = cursor.execute("PRAGMA foreign_keys").fetchone()
            if not fk or fk[0] != 1:
                raise RelationalDBError(
                    "No se pudo activar PRAGMA foreign_keys en la conexión SQLite."
                )

            modo_real = str(modo[0]).lower() if modo else "desconocido"
            if ruta is not None and modo_real != "wal":
                logger.warning(
                    "SQLite no activó el modo WAL (modo actual: %s). "
                    "Verifica que la BD no esté en una unidad de red o carpeta sincronizada.",
                    modo_real,
                )
        finally:
            cursor.close()

    return engine


# ---------------------------------------------------------------------------
# Clase principal
# ---------------------------------------------------------------------------
class RelationalDatabase:
    """Encapsula el Engine, la fábrica de sesiones y la creación de tablas.

    Args:
        db_path: Ruta del archivo ``.db``. ``None`` usa la variable de entorno
            ``ASISTENCIA_DB_PATH`` o ``DEFAULT_DB_PATH``. ``":memory:"`` crea una
            base temporal (útil para pruebas).
        echo: Si es ``True``, imprime el SQL generado (depuración).
        timeout_s: Segundos que una conexión espera un bloqueo antes de fallar.

    Raises:
        RelationalDBError: Si no se puede crear la carpeta o el motor de BD.
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        echo: bool = False,
        timeout_s: float = DEFAULT_BUSY_TIMEOUT_S,
    ) -> None:
        self._db_path: Path | None = _resolver_ruta(db_path)

        try:
            if self._db_path is not None:
                self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._engine: Engine = _crear_engine(
                self._db_path, echo=echo, timeout_s=timeout_s
            )
        except OSError as exc:
            raise RelationalDBError(
                f"No se pudo preparar la carpeta de la base de datos: {exc}"
            ) from exc
        except SQLAlchemyError as exc:
            raise RelationalDBError(f"No se pudo crear el motor de SQLite: {exc}") from exc

        # expire_on_commit=False: los objetos siguen siendo legibles después del
        # commit/cierre de sesión (evita DetachedInstanceError al pasarlos a la GUI).
        self._session_factory: sessionmaker[Session] = sessionmaker(
            bind=self._engine,
            autoflush=True,
            expire_on_commit=False,
        )
        logger.info(
            "Base de datos relacional configurada en: %s",
            self._db_path if self._db_path else _MEMORY_DB,
        )

    # -- Propiedades --------------------------------------------------------
    @property
    def engine(self) -> Engine:
        """Engine de SQLAlchemy (para uso avanzado o pruebas)."""
        return self._engine

    @property
    def db_path(self) -> Path | None:
        """Ruta absoluta del archivo ``.db`` o ``None`` si es una base en memoria."""
        return self._db_path

    # -- Ciclo de vida ------------------------------------------------------
    def init_db(self) -> None:
        """Crea las tablas si no existen (idempotente: se puede llamar siempre).

        Raises:
            RelationalDBError: Si falla la creación del esquema.
        """
        try:
            Base.metadata.create_all(self._engine)
        except SQLAlchemyError as exc:
            raise RelationalDBError(f"Error al crear las tablas: {exc}") from exc
        logger.info("Esquema relacional verificado/creado.")

    def close(self) -> None:
        """Cierra todas las conexiones del pool. Llamar al cerrar la aplicación."""
        self._engine.dispose()
        logger.info("Conexiones de la base de datos relacional cerradas.")

    def __enter__(self) -> "RelationalDatabase":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    # -- Sesiones -----------------------------------------------------------
    def new_session(self) -> Session:
        """Devuelve una sesión nueva. El llamador es responsable de cerrarla.

        Prefiere ``session_scope()``; usa este método sólo si necesitas controlar
        manualmente el ciclo de vida de la sesión.
        """
        return self._session_factory()

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """Contexto transaccional: commit al terminar, rollback ante error, siempre close.

        Las excepciones se re-lanzan sin modificar (p. ej. ``IntegrityError``) para
        que ``service.py`` las traduzca a errores de negocio.

        Yields:
            Session: Sesión activa; una por hilo/operación (no compartir entre hilos).

        Example::

            with db.session_scope() as session:
                session.add(Log(id_usuario=uid, tipo=TipoAcceso.ENTRADA))
        """
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception as exc:
            session.rollback()
            logger.warning(
                "Transacción revertida por %s: %s", type(exc).__name__, exc
            )
            raise
        finally:
            session.close()

    # -- Diagnóstico --------------------------------------------------------
    def check_health(self) -> bool:
        """Comprueba que la base responde a una consulta trivial.

        Returns:
            bool: ``True`` si la conexión funciona, ``False`` en caso contrario.
        """
        try:
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except SQLAlchemyError as exc:
            logger.error("Fallo en el chequeo de salud de la BD: %s", exc)
            return False

    def get_pragmas(self) -> dict[str, Any]:
        """Devuelve los PRAGMAs efectivos de una conexión (útil para pruebas/diagnóstico).

        Returns:
            dict: ``foreign_keys``, ``journal_mode``, ``synchronous`` y ``busy_timeout``.

        Raises:
            RelationalDBError: Si no se pueden consultar.
        """
        nombres = ("foreign_keys", "journal_mode", "synchronous", "busy_timeout")
        try:
            with self._engine.connect() as conn:
                return {
                    n: conn.exec_driver_sql(f"PRAGMA {n}").scalar() for n in nombres
                }
        except SQLAlchemyError as exc:
            raise RelationalDBError(f"No se pudieron leer los PRAGMAs: {exc}") from exc


# ---------------------------------------------------------------------------
# Instancia compartida (singleton seguro entre hilos)
# ---------------------------------------------------------------------------
_default_db: RelationalDatabase | None = None
_default_lock = threading.Lock()


def get_database(db_path: str | Path | None = None) -> RelationalDatabase:
    """Devuelve la instancia compartida de ``RelationalDatabase`` (la crea si no existe).

    La primera llamada define la ruta y ejecuta ``init_db()``. Es segura para
    llamarse desde varios hilos a la vez.

    Args:
        db_path: Ruta del ``.db``; sólo se respeta en la primera llamada.

    Returns:
        RelationalDatabase: Instancia lista para usar.

    Raises:
        RelationalDBError: Si se pide una ruta distinta a la ya inicializada
            (usa ``reset_default_database()`` primero) o si falla la inicialización.
    """
    global _default_db
    with _default_lock:
        if _default_db is None:
            nueva = RelationalDatabase(db_path)
            nueva.init_db()
            _default_db = nueva
        elif db_path is not None and _resolver_ruta(db_path) != _default_db.db_path:
            raise RelationalDBError(
                "Ya existe una base de datos inicializada con otra ruta. "
                "Llama a reset_default_database() antes de cambiarla."
            )
        return _default_db


def reset_default_database() -> None:
    """Cierra y descarta la instancia compartida (pruebas o cierre de la aplicación)."""
    global _default_db
    with _default_lock:
        if _default_db is not None:
            _default_db.close()
            _default_db = None