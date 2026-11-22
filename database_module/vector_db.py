"""
vector_db.py
============
Gestión de la base de datos vectorial (ChromaDB persistente en local) del Módulo 2.

Responsabilidades:
    * Mantener un cliente persistente de ChromaDB en ``data/chroma_storage``.
    * Guardar los 5 embeddings (uno por pose) de cada usuario, vinculados a su UUID.
    * Eliminar todos los embeddings de un usuario (cuando se borra de SQLite).
    * Buscar el vecino más cercano de un embedding nuevo y decidir, mediante un
      **umbral de similitud**, si es un usuario conocido o un rostro desconocido.

Modelo de datos en Chroma (una colección):
    * ``id``        -> ``"<uuid_usuario>:<pose>"`` (determinista; permite upsert idempotente).
    * ``embedding`` -> vector float32 normalizado (norma L2 = 1).
    * ``metadata``  -> ``{"id_usuario": "<uuid>", "pose": "<frente|izquierda|...>"}``.

Métrica:
    Distancia coseno. ``similitud = 1 - distancia_coseno`` (1.0 = idéntico, 0.0 = sin relación).

Privacidad:
    Los embeddings son datos biométricos: este módulo nunca los escribe en el log
    y la telemetría de ChromaDB está desactivada.

Notas:
    * Los 5 vectores deben provenir del **mismo modelo** de DeepFace. La dimensión
      (128, 512, ...) queda fijada por el primer registro; si Dev 1 cambia de modelo
      hay que vaciar la colección y volver a registrar a los usuarios.
    * El umbral por defecto es un punto de partida: calíbralo con fotos reales del
      laboratorio (ver ``DEFAULT_UMBRAL_SIMILITUD``).
"""

import enum
import logging
import os
import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from chromadb.config import Settings
from numpy.typing import ArrayLike

__all__ = [
    "PoseFacial",
    "ResultadoBusqueda",
    "VectorDBError",
    "VectorDatabase",
    "get_vector_database",
    "reset_default_vector_database",
    "VECTOR_PATH_ENV_VAR",
    "DEFAULT_CHROMA_PATH",
    "DEFAULT_COLLECTION_NAME",
    "DEFAULT_UMBRAL_SIMILITUD",
    "VECTORES_POR_USUARIO",
]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuración por defecto
# ---------------------------------------------------------------------------
VECTOR_PATH_ENV_VAR: str = "ASISTENCIA_CHROMA_PATH"
"""Variable de entorno que permite sobrescribir la carpeta de ChromaDB."""

DEFAULT_CHROMA_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "chroma_storage"
)
"""Ruta por defecto: ``<raíz del proyecto>/data/chroma_storage``."""

DEFAULT_COLLECTION_NAME: str = "rostros_usuarios"
VECTORES_POR_USUARIO: int = 5

DEFAULT_UMBRAL_SIMILITUD: float = 0.70
"""Similitud coseno mínima (0-1) para aceptar una coincidencia.

Es un valor inicial genérico, NO universal: depende del modelo de DeepFace que use
el Dev 1. DeepFace publica umbrales de *distancia coseno* por modelo (p. ej.
Facenet512 ≈ 0.30, Facenet ≈ 0.40, ArcFace/VGG-Face ≈ 0.68; verifica los valores
de tu versión). La conversión es ``umbral_similitud = 1 - umbral_distancia``.
Lo ideal es calibrarlo midiendo similitudes entre personas distintas y entre
fotos de la misma persona en el laboratorio.
"""

_ESPACIO_COSENO: str = "cosine"
_EPSILON: float = 1e-12


class VectorDBError(Exception):
    """Error al inicializar, consultar o modificar la base de datos vectorial."""


@contextmanager
def _errores_chroma(accion: str) -> Iterator[None]:
    """Traduce cualquier excepción de ChromaDB a ``VectorDBError`` con contexto."""
    try:
        yield
    except VectorDBError:
        raise
    except Exception as exc:  # ChromaDB lanza tipos muy variados según la versión.
        raise VectorDBError(f"Error de ChromaDB al {accion}: {exc}") from exc


# ---------------------------------------------------------------------------
# Tipos públicos
# ---------------------------------------------------------------------------
class PoseFacial(str, enum.Enum):
    """Las 5 poses del registro. El orden de definición es el orden canónico."""

    FRENTE = "frente"
    IZQUIERDA = "izquierda"
    DERECHA = "derecha"
    ARRIBA = "arriba"
    ABAJO = "abajo"

    @classmethod
    def desde_texto(cls, texto: str) -> "PoseFacial":
        """Convierte un texto ("Frente", "izquierda"...) a ``PoseFacial``.

        Raises:
            ValueError: Si el texto no corresponde a una pose válida.
        """
        if isinstance(texto, str):
            buscado = texto.strip().casefold()
            for pose in cls:
                if pose.value == buscado:
                    return pose
        raise ValueError(
            f"Pose inválida: {texto!r}. Valores permitidos: "
            f"{', '.join(p.value for p in cls)}."
        )


@dataclass(frozen=True, slots=True)
class ResultadoBusqueda:
    """Resultado de comparar un embedding contra todos los registrados.

    Attributes:
        reconocido: ``True`` si la mejor coincidencia alcanza el umbral.
        id_usuario: UUID del usuario **sólo si** ``reconocido`` es ``True``;
            ``None`` si el rostro es desconocido (evita usar un id no confiable).
        similitud: Similitud coseno de la mejor coincidencia (0.0 si la colección
            está vacía). Se informa aunque no se alcance el umbral (útil para calibrar).
        distancia: Distancia coseno de la mejor coincidencia (``None`` si no hay datos).
        pose: Pose del vector que coincidió mejor (``None`` si no se reconoció).
        umbral: Umbral de similitud aplicado en esta búsqueda.
    """

    reconocido: bool
    id_usuario: str | None
    similitud: float
    distancia: float | None
    pose: str | None
    umbral: float


# ---------------------------------------------------------------------------
# Validación de entradas
# ---------------------------------------------------------------------------
def _validar_uuid(id_usuario: str) -> str:
    """Verifica que ``id_usuario`` sea un UUID válido y lo devuelve en su forma canónica."""
    if not isinstance(id_usuario, str) or not id_usuario.strip():
        raise ValueError("id_usuario debe ser una cadena UUID no vacía.")
    try:
        return str(uuid.UUID(id_usuario.strip()))
    except ValueError as exc:
        raise ValueError(f"id_usuario no es un UUID válido: {id_usuario!r}.") from exc


def _preparar_vector(vector: ArrayLike, nombre: str = "embedding") -> np.ndarray:
    """Valida un embedding y lo devuelve como float32 1-D normalizado (norma L2 = 1).

    Raises:
        ValueError: Si no es numérico, no es 1-D, está vacío, contiene NaN/inf o es nulo.
    """
    try:
        arr = np.asarray(vector, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{nombre} debe ser una secuencia numérica: {exc}") from exc

    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{nombre} debe ser un vector 1-D no vacío (forma: {arr.shape}).")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{nombre} contiene valores NaN o infinitos.")
    norma = float(np.linalg.norm(arr))
    if norma < _EPSILON:
        raise ValueError(f"{nombre} tiene norma cero (vector nulo).")
    return (arr / norma).astype(np.float32)


def _preparar_lote(
    embeddings: Mapping[PoseFacial | str, ArrayLike] | Sequence[ArrayLike] | np.ndarray,
) -> dict[PoseFacial, np.ndarray]:
    """Convierte la entrada del Dev 1 en ``{pose: vector_normalizado}`` con las 5 poses.

    Formatos aceptados:
        * Secuencia/ndarray de forma ``(5, D)`` en el orden canónico:
          frente, izquierda, derecha, arriba, abajo.
        * Diccionario ``{pose: vector}`` con las 5 poses (claves ``PoseFacial`` o texto).

    Raises:
        ValueError: Si faltan/sobran poses o algún vector es inválido o de otra dimensión.
    """
    lote: dict[PoseFacial, np.ndarray] = {}

    if isinstance(embeddings, Mapping):
        for clave, vector in embeddings.items():
            pose = clave if isinstance(clave, PoseFacial) else PoseFacial.desde_texto(clave)
            if pose in lote:
                raise ValueError(f"Pose duplicada en los embeddings: {pose.value}.")
            lote[pose] = _preparar_vector(vector, f"embedding[{pose.value}]")
    else:
        try:
            matriz = np.asarray(embeddings, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Los embeddings deben formar una matriz ({VECTORES_POR_USUARIO}, D): {exc}"
            ) from exc
        if matriz.ndim != 2 or matriz.shape[0] != VECTORES_POR_USUARIO:
            raise ValueError(
                f"Se esperaban {VECTORES_POR_USUARIO} embeddings (forma ({VECTORES_POR_USUARIO}, D)); "
                f"se recibió forma {matriz.shape}."
            )
        for pose, fila in zip(PoseFacial, matriz):
            lote[pose] = _preparar_vector(fila, f"embedding[{pose.value}]")

    faltantes = [p.value for p in PoseFacial if p not in lote]
    if faltantes:
        raise ValueError(f"Faltan embeddings de las poses: {', '.join(faltantes)}.")

    dimensiones = {v.shape[0] for v in lote.values()}
    if len(dimensiones) != 1:
        raise ValueError(f"Los 5 embeddings tienen dimensiones distintas: {sorted(dimensiones)}.")
    return lote


def _resolver_ruta(persist_path: str | Path | None) -> Path:
    """Prioridad: argumento explícito > variable de entorno > ``DEFAULT_CHROMA_PATH``."""
    candidato = persist_path or os.environ.get(VECTOR_PATH_ENV_VAR)
    ruta = Path(candidato).expanduser().resolve() if candidato else DEFAULT_CHROMA_PATH
    if ruta.exists() and not ruta.is_dir():
        raise VectorDBError(f"La ruta de ChromaDB existe pero no es una carpeta: {ruta}")
    return ruta


def _validar_umbral(umbral: float) -> float:
    """El umbral de similitud debe estar en el rango [0, 1]."""
    if isinstance(umbral, bool) or not isinstance(umbral, (int, float)):
        raise ValueError("umbral_similitud debe ser un número.")
    if not 0.0 <= float(umbral) <= 1.0:
        raise ValueError(f"umbral_similitud debe estar entre 0 y 1 (recibido: {umbral}).")
    return float(umbral)


def _espacio_de(coleccion: Any) -> str | None:
    """Obtiene la métrica HNSW de una colección (compatible con varias versiones)."""
    try:
        config = getattr(coleccion, "configuration", None)
        if config and config.get("hnsw"):
            return config["hnsw"].get("space")
    except Exception:  # noqa: BLE001 - la forma de `configuration` cambia entre versiones.
        pass
    return (coleccion.metadata or {}).get("hnsw:space")


# ---------------------------------------------------------------------------
# Clase principal
# ---------------------------------------------------------------------------
class VectorDatabase:
    """Cliente persistente de ChromaDB con operaciones de alto nivel para el sistema.

    Todas las operaciones públicas son seguras entre hilos (usan un ``RLock``).

    Args:
        persist_path: Carpeta de persistencia. ``None`` usa la variable de entorno
            ``ASISTENCIA_CHROMA_PATH`` o ``DEFAULT_CHROMA_PATH``.
        collection_name: Nombre de la colección de Chroma.
        umbral_similitud: Umbral por defecto (0-1) para reconocer a un usuario.
        dimension: Dimensión esperada de los embeddings (p. ej. 128 o 512). Si es
            ``None`` se infiere de los datos existentes o del primer registro.

    Raises:
        ValueError: Si el umbral está fuera de rango.
        VectorDBError: Si no se puede abrir la base, la colección usa otra métrica
            o la dimensión no coincide con los datos ya guardados.
    """

    def __init__(
        self,
        persist_path: str | Path | None = None,
        *,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        umbral_similitud: float = DEFAULT_UMBRAL_SIMILITUD,
        dimension: int | None = None,
    ) -> None:
        self._umbral = _validar_umbral(umbral_similitud)
        self._path = _resolver_ruta(persist_path)
        self._collection_name = collection_name
        self._lock = threading.RLock()
        self._dimension: int | None = None
        self._cerrada = False

        try:
            self._path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise VectorDBError(f"No se pudo crear la carpeta de ChromaDB: {exc}") from exc

        with _errores_chroma("abrir la base de datos vectorial"):
            self._client = chromadb.PersistentClient(
                path=str(self._path),
                settings=Settings(anonymized_telemetry=False),
            )
            # embedding_function=None: nosotros aportamos los vectores (DeepFace), así
            # Chroma nunca intenta descargar ni ejecutar su modelo de texto por defecto.
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": _ESPACIO_COSENO},
                embedding_function=None,
            )

        espacio = _espacio_de(self._collection)
        if espacio != _ESPACIO_COSENO:
            raise VectorDBError(
                f"La colección '{collection_name}' usa la métrica '{espacio}', no 'cosine'. "
                "Elimina la carpeta de ChromaDB o usa otro nombre de colección."
            )

        self._dimension = self._detectar_dimension_existente()
        if dimension is not None:
            if self._dimension is not None and dimension != self._dimension:
                raise VectorDBError(
                    f"Se esperaba dimensión {dimension} pero la colección ya contiene "
                    f"vectores de dimensión {self._dimension}."
                )
            self._dimension = dimension

        logger.info(
            "ChromaDB listo en %s (colección '%s', %d vectores, dimensión=%s).",
            self._path,
            collection_name,
            self.contar_vectores(),
            self._dimension if self._dimension is not None else "por definir",
        )

    # -- Propiedades --------------------------------------------------------
    @property
    def persist_path(self) -> Path:
        """Carpeta de persistencia de ChromaDB."""
        return self._path

    @property
    def dimension(self) -> int | None:
        """Dimensión de los embeddings (``None`` si aún no hay datos ni se configuró)."""
        return self._dimension

    @property
    def umbral_similitud(self) -> float:
        """Umbral de similitud por defecto."""
        return self._umbral

    # -- Auxiliares internos ------------------------------------------------
    def _detectar_dimension_existente(self) -> int | None:
        """Lee un vector guardado (si existe) para conocer la dimensión de la colección."""
        with _errores_chroma("leer la dimensión de la colección"):
            muestra = self._collection.get(limit=1, include=["embeddings"])
        embeddings = muestra.get("embeddings")
        if embeddings is not None and len(embeddings) > 0:
            return int(len(embeddings[0]))
        return None

    def _verificar_dimension(self, dimension: int) -> None:
        if self._dimension is not None and dimension != self._dimension:
            raise VectorDBError(
                f"El embedding tiene dimensión {dimension} pero la colección usa "
                f"{self._dimension}. ¿Cambió el modelo de DeepFace? En ese caso hay que "
                "vaciar la colección y volver a registrar a los usuarios."
            )

    def _ids_de_usuario(self, id_usuario: str) -> list[str]:
        """IDs de Chroma de todos los vectores de un usuario (debe llamarse con el lock)."""
        with _errores_chroma("consultar los vectores del usuario"):
            resultado = self._collection.get(where={"id_usuario": id_usuario}, include=[])
        return list(resultado["ids"])

    @staticmethod
    def _id_vector(id_usuario: str, pose: PoseFacial) -> str:
        return f"{id_usuario}:{pose.value}"

    # -- Escritura ----------------------------------------------------------
    def guardar_embeddings(
        self,
        id_usuario: str,
        embeddings: Mapping[PoseFacial | str, ArrayLike] | Sequence[ArrayLike] | np.ndarray,
        *,
        reemplazar: bool = False,
    ) -> int:
        """Guarda los 5 embeddings (uno por pose) de un usuario, vinculados a su UUID.

        Args:
            id_usuario: UUID del usuario (el mismo de la tabla ``usuarios``).
            embeddings: Matriz ``(5, D)`` en el orden frente, izquierda, derecha,
                arriba, abajo; o dict ``{pose: vector}`` con las 5 poses.
            reemplazar: Si es ``True`` y el usuario ya tenía vectores, los sustituye
                (re-registro). Si es ``False`` y ya existen, lanza ``VectorDBError``.

        Returns:
            int: Número de vectores guardados (siempre 5).

        Raises:
            ValueError: Si el UUID o los embeddings son inválidos.
            VectorDBError: Si el usuario ya tiene vectores (sin ``reemplazar``), la
                dimensión no coincide con la colección o falla ChromaDB.
        """
        uid = _validar_uuid(id_usuario)
        lote = _preparar_lote(embeddings)
        dimension = next(iter(lote.values())).shape[0]

        ids = [self._id_vector(uid, pose) for pose in lote]
        vectores = [lote[pose].tolist() for pose in lote]
        metadatos = [{"id_usuario": uid, "pose": pose.value} for pose in lote]

        with self._lock:
            self._verificar_dimension(dimension)
            existentes = self._ids_de_usuario(uid)
            if existentes and not reemplazar:
                raise VectorDBError(
                    f"El usuario {uid} ya tiene {len(existentes)} vectores registrados. "
                    "Usa reemplazar=True para sustituirlos."
                )

            # upsert sobre IDs deterministas: primero se escriben los nuevos y después
            # se eliminan los sobrantes, así nunca queda el usuario sin vectores.
            with _errores_chroma("guardar los embeddings"):
                self._collection.upsert(ids=ids, embeddings=vectores, metadatas=metadatos)
                sobrantes = [i for i in existentes if i not in set(ids)]
                if sobrantes:
                    self._collection.delete(ids=sobrantes)

            self._dimension = dimension

        logger.info("Guardados %d embeddings para el usuario %s.", len(ids), uid)
        return len(ids)

    def eliminar_embeddings(self, id_usuario: str) -> int:
        """Elimina todos los embeddings de un usuario (usar cuando se borra de SQLite).

        Es idempotente: si el usuario no tiene vectores, devuelve 0 sin error.

        Args:
            id_usuario: UUID del usuario.

        Returns:
            int: Cantidad de vectores eliminados.

        Raises:
            ValueError: Si el UUID es inválido.
            VectorDBError: Si falla ChromaDB.
        """
        uid = _validar_uuid(id_usuario)
        with self._lock:
            existentes = self._ids_de_usuario(uid)
            if not existentes:
                return 0
            with _errores_chroma("eliminar los embeddings"):
                self._collection.delete(ids=existentes)
        logger.info("Eliminados %d embeddings del usuario %s.", len(existentes), uid)
        return len(existentes)

    # -- Búsqueda -----------------------------------------------------------
    def buscar_vecino_mas_cercano(
        self,
        embedding: ArrayLike,
        *,
        umbral_similitud: float | None = None,
    ) -> ResultadoBusqueda:
        """Busca el vector registrado más parecido y decide si es un usuario conocido.

        Se compara contra los vectores de **todos** los usuarios y poses; si el más
        cercano alcanza el umbral, se devuelve el UUID de su dueño. Si no, el rostro
        se considera desconocido (``reconocido=False`` e ``id_usuario=None``).

        Args:
            embedding: Vector de la foto de entrada/salida.
            umbral_similitud: Umbral (0-1) para esta consulta; ``None`` usa el de la instancia.

        Returns:
            ResultadoBusqueda: Resultado con la similitud real aunque sea rechazado.
            Con la colección vacía devuelve ``reconocido=False`` sin lanzar error.

        Raises:
            ValueError: Si el embedding o el umbral son inválidos.
            VectorDBError: Si la dimensión no coincide o falla ChromaDB.
        """
        umbral = self._umbral if umbral_similitud is None else _validar_umbral(umbral_similitud)
        consulta = _preparar_vector(embedding, "embedding de consulta")

        with self._lock:
            self._verificar_dimension(consulta.shape[0])
            with _errores_chroma("buscar el vecino más cercano"):
                if self._collection.count() == 0:
                    return ResultadoBusqueda(False, None, 0.0, None, None, umbral)
                respuesta = self._collection.query(
                    query_embeddings=[consulta.tolist()],
                    n_results=1,
                    include=["metadatas", "distances"],
                )

        distancias = respuesta.get("distances") or [[]]
        metadatos = respuesta.get("metadatas") or [[]]
        if not distancias[0] or not metadatos[0]:
            return ResultadoBusqueda(False, None, 0.0, None, None, umbral)

        distancia = float(distancias[0][0])
        similitud = max(-1.0, min(1.0, 1.0 - distancia))
        meta = metadatos[0][0] or {}
        reconocido = similitud >= umbral and "id_usuario" in meta

        return ResultadoBusqueda(
            reconocido=reconocido,
            id_usuario=str(meta["id_usuario"]) if reconocido else None,
            similitud=round(similitud, 6),
            distancia=round(distancia, 6),
            pose=str(meta.get("pose")) if reconocido else None,
            umbral=umbral,
        )

    # -- Consultas auxiliares -----------------------------------------------
    def existe_usuario(self, id_usuario: str) -> bool:
        """Indica si el usuario tiene al menos un vector guardado."""
        uid = _validar_uuid(id_usuario)
        with self._lock:
            return len(self._ids_de_usuario(uid)) > 0

    def contar_vectores(self, id_usuario: str | None = None) -> int:
        """Cuenta los vectores de un usuario, o todos los de la colección si es ``None``."""
        with self._lock:
            if id_usuario is not None:
                return len(self._ids_de_usuario(_validar_uuid(id_usuario)))
            with _errores_chroma("contar los vectores"):
                return int(self._collection.count())

    def listar_ids_usuarios(self) -> set[str]:
        """UUIDs de todos los usuarios con vectores (útil para detectar huérfanos vs SQLite)."""
        with self._lock, _errores_chroma("listar los usuarios"):
            resultado = self._collection.get(include=["metadatas"])
        return {m["id_usuario"] for m in (resultado.get("metadatas") or []) if m}

    # -- Ciclo de vida ------------------------------------------------------
    def close(self) -> None:
        """Libera los archivos abiertos de ChromaDB. Es idempotente.

        ChromaDB persiste en cada escritura, así que no hace falta para no perder datos.
        Sirve para soltar los archivos al cerrar la aplicación o en las pruebas: en
        Windows, mientras estén abiertos impiden borrar o mover la carpeta. Después de
        llamarlo, esta instancia ya no debe usarse (se puede crear otra sobre la misma ruta).
        """
        with self._lock:
            if self._cerrada:
                return
            self._cerrada = True
            cerrar = getattr(self._client, "close", None)  # disponible en ChromaDB 1.x
            if callable(cerrar):
                try:
                    cerrar()
                except Exception as exc:  # noqa: BLE001 - cerrar nunca debe romper el apagado.
                    logger.warning("No se pudo cerrar limpiamente ChromaDB: %s", exc)
        logger.info("Cliente de ChromaDB cerrado (%s).", self._path)


# ---------------------------------------------------------------------------
# Instancia compartida (singleton seguro entre hilos)
# ---------------------------------------------------------------------------
_default_vdb: VectorDatabase | None = None
_default_lock = threading.Lock()


def get_vector_database(persist_path: str | Path | None = None) -> VectorDatabase:
    """Devuelve la instancia compartida de ``VectorDatabase`` (la crea si no existe).

    Segura para llamarse desde varios hilos. ``persist_path`` sólo se respeta en la
    primera llamada.

    Raises:
        VectorDBError: Si se pide una ruta distinta a la ya inicializada o falla Chroma.
    """
    global _default_vdb
    with _default_lock:
        if _default_vdb is None:
            _default_vdb = VectorDatabase(persist_path)
        elif persist_path is not None and _resolver_ruta(persist_path) != _default_vdb.persist_path:
            raise VectorDBError(
                "Ya existe una base vectorial inicializada con otra ruta. "
                "Llama a reset_default_vector_database() antes de cambiarla."
            )
        return _default_vdb


def reset_default_vector_database() -> None:
    """Cierra y descarta la instancia compartida (pruebas o cierre de la aplicación)."""
    global _default_vdb
    with _default_lock:
        if _default_vdb is not None:
            _default_vdb.close()
        _default_vdb = None