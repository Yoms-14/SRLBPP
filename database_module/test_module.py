"""
test_module.py
==============
Pruebas del Módulo 2 (Bases de Datos) con embeddings **simulados** de 512 dimensiones
generados con numpy. No necesita cámara, OpenCV, MediaPipe ni DeepFace.

Cómo ejecutarlas (desde la raíz del proyecto)::

    python -m unittest database_module.test_module -v
    python database_module/test_module.py
    pytest database_module/test_module.py -v        # opcional, si tienes pytest

Qué cubre:
    * Flujo completo de un día en el laboratorio (registro -> entradas -> rechazo -> salidas
      -> consulta diaria -> baja de usuario).
    * Registro de usuarios y consistencia entre SQLite y ChromaDB (rollback y compensación).
    * Acceso de usuarios conocidos, rechazo de rostros desconocidos y umbral de similitud.
    * Consulta diaria (límites de día, orden, formatos de fecha).
    * Eliminación, auditoría de consistencia y reparación de vectores huérfanos.
    * Concurrencia con hilos (registros, accesos y lecturas simultáneas).
    * PRAGMAs de SQLite, persistencia de ChromaDB y la API pública del paquete.

Aislamiento y limpieza:
    * Cada prueba trabaja en una carpeta temporal propia (``asistencia_test_*`` dentro de la
      carpeta temporal del sistema). NUNCA toca ``data/`` ni las bases reales.
    * Al terminar cada prueba se cierran las conexiones (SQLite y ChromaDB) y se borra la
      carpeta, con reintentos porque en Windows un archivo abierto impide borrarla.
    * ``tearDownModule`` hace una última revisión y avisa si quedó algo sin borrar.

Reproducibilidad:
    Los vectores salen de un generador con semilla fija (``SEED``). Para probar con otra
    semilla: ``ASISTENCIA_TEST_SEED=123 python -m unittest database_module.test_module``.
"""

import gc
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unittest
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from sqlalchemy import event, func, select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

# Permite ejecutar este archivo directamente (python database_module/test_module.py).
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import database_module as dm  # noqa: E402
from database_module.models import Log, Usuario, generar_uuid  # noqa: E402

# ---------------------------------------------------------------------------
# Constantes y utilidades de datos simulados
# ---------------------------------------------------------------------------
DIM: int = 512
"""Dimensión de los embeddings simulados (p. ej. Facenet512 / ArcFace)."""

SEED: int = int(os.environ.get("ASISTENCIA_TEST_SEED", "20261122"))
RUIDO_POSE: float = 0.25
"""Variación entre las 5 poses y entre fotos de la misma persona (similitud ≈ 0.94)."""

ROLES: list[str] = dm.RolUsuario.valores()
DIA: datetime = datetime(2026, 11, 22)
DIA_TXT: str = "2026-11-22"

_DIRECTORIOS_TEMPORALES: list[Path] = []


@dataclass(frozen=True)
class Persona:
    """Persona simulada: un 'rostro base' y sus 5 embeddings de registro (una por pose)."""

    base: np.ndarray
    embeddings: np.ndarray  # forma (5, DIM): frente, izquierda, derecha, arriba, abajo

    def foto(self, rng: np.random.Generator, ruido: float = RUIDO_POSE) -> np.ndarray:
        """Embedding de una foto nueva de esta persona (entrada/salida del laboratorio)."""
        return self.base + ruido * rng.normal(size=DIM)


def crear_persona(rng: np.random.Generator) -> Persona:
    """Genera una persona simulada con 5 poses parecidas entre sí."""
    base = rng.normal(size=DIM)
    poses = np.stack([base + RUIDO_POSE * rng.normal(size=DIM) for _ in range(5)])
    return Persona(base=base, embeddings=poses)


def rostro_desconocido(rng: np.random.Generator) -> np.ndarray:
    """Embedding aleatorio sin relación con ninguna persona registrada (similitud ≈ 0)."""
    return rng.normal(size=DIM)


def exigir(condicion: bool, mensaje: str) -> None:
    """Como ``assert`` pero funciona aunque Python corra con -O; útil dentro de hilos."""
    if not condicion:
        raise AssertionError(mensaje)


# ---------------------------------------------------------------------------
# Utilidades de limpieza y concurrencia
# ---------------------------------------------------------------------------
def _crear_directorio_temporal() -> Path:
    ruta = Path(tempfile.mkdtemp(prefix="asistencia_test_"))
    _DIRECTORIOS_TEMPORALES.append(ruta)
    return ruta


def _borrar_directorio(ruta: Path, intentos: int = 6, espera: float = 0.4) -> bool:
    """Borra una carpeta con reintentos (en Windows los archivos recién cerrados pueden
    tardar un instante en liberarse). Devuelve ``True`` si ya no existe."""
    for _ in range(intentos):
        gc.collect()
        try:
            shutil.rmtree(ruta)
        except FileNotFoundError:
            return True
        except OSError:
            time.sleep(espera)
        else:
            return True
    return not ruta.exists()


def ejecutar_en_hilos(
    tarea: Callable[[int], None], cantidad: int, timeout: float = 120.0
) -> list[str]:
    """Ejecuta ``tarea(i)`` en ``cantidad`` hilos que arrancan a la vez (Barrier).

    Cualquier excepción (incluidos fallos de aserción) se captura y se devuelve como
    texto, porque un error dentro de un hilo no haría fallar la prueba por sí solo.

    Returns:
        Lista de errores; vacía si todo salió bien y ningún hilo quedó colgado.
    """
    barrera = threading.Barrier(cantidad)
    errores: list[str] = []
    candado = threading.Lock()

    def envoltura(i: int) -> None:
        try:
            barrera.wait(timeout=timeout)
            tarea(i)
        except BaseException as exc:  # noqa: BLE001
            with candado:
                errores.append(f"hilo {i}: {exc!r}")

    hilos = [
        threading.Thread(target=envoltura, args=(i,), name=f"test-{i}", daemon=True)
        for i in range(cantidad)
    ]
    for hilo in hilos:
        hilo.start()
    for hilo in hilos:
        hilo.join(timeout)
    colgados = [h.name for h in hilos if h.is_alive()]
    if colgados:
        errores.append(f"hilos sin terminar (posible bloqueo): {colgados}")
    return errores


# ---------------------------------------------------------------------------
# Clase base: bases de datos temporales por prueba
# ---------------------------------------------------------------------------
class BaseConBasesTemporales(unittest.TestCase):
    """Crea SQLite y ChromaDB en una carpeta temporal y las elimina al terminar."""

    def setUp(self) -> None:
        self.rng = np.random.default_rng(SEED)
        self.dir = _crear_directorio_temporal()
        # Cleanups en orden LIFO: primero Chroma, luego SQLite, al final se borra la carpeta.
        self.addCleanup(self._borrar_carpeta)

        self.rdb = dm.RelationalDatabase(self.dir / "test_asistencia.db")
        self.rdb.init_db()
        self.addCleanup(self.rdb.close)

        self.vdb = dm.VectorDatabase(self.dir / "chroma_storage")
        self.addCleanup(self.vdb.close)

        self.svc = dm.AsistenciaService(self.rdb, self.vdb)

    def _borrar_carpeta(self) -> None:
        if not _borrar_directorio(self.dir):
            warnings.warn(f"No se pudo eliminar la carpeta temporal: {self.dir}")

    # -- Ayudas de consulta -------------------------------------------------
    def contar_usuarios(self) -> int:
        with self.rdb.session_scope() as session:
            return int(session.scalar(select(func.count(Usuario.id))) or 0)

    def contar_logs(self) -> int:
        with self.rdb.session_scope() as session:
            return int(session.scalar(select(func.count(Log.id_registro))) or 0)

    def registrar(self, nombre: str, rol: str, persona: Persona) -> str:
        """Registra a una persona y devuelve su UUID (falla la prueba si no se pudo)."""
        r = self.svc.registrar_nuevo_usuario(nombre, rol, persona.embeddings)
        self.assertTrue(r["ok"], r)
        return r["usuario"]["id"]

    def acceso(
        self, persona: Persona, tipo: str, momento: datetime, svc: dm.AsistenciaService | None = None
    ) -> dict[str, Any]:
        """Simula que la persona se pone frente a la cámara en un momento dado."""
        return (svc or self.svc).registrar_acceso(
            persona.foto(self.rng), tipo, fecha_hora=momento
        )

    # -- Aserción del contrato de respuesta ---------------------------------
    def assertRespuesta(self, r: dict[str, Any], ok: bool, codigo: str) -> None:
        self.assertIsInstance(r, dict)
        for clave in ("ok", "codigo", "mensaje"):
            self.assertIn(clave, r, r)
        self.assertIs(r["ok"], ok, r)
        self.assertEqual(r["codigo"], codigo, r)
        self.assertIsInstance(r["mensaje"], str)
        self.assertTrue(r["mensaje"].strip(), "el mensaje no debe estar vacío")
        if not ok:
            self.assertIn("detalle", r, "los errores incluyen 'detalle' para depuración")


# ---------------------------------------------------------------------------
# 1. Flujo completo de extremo a extremo
# ---------------------------------------------------------------------------
class TestFlujoCompleto(BaseConBasesTemporales):
    def test_un_dia_completo_en_el_laboratorio(self) -> None:
        ana = crear_persona(self.rng)
        luis = crear_persona(self.rng)
        carla = crear_persona(self.rng)

        # Registro (con rol dado como texto, igual que lo entrega el ComboBox).
        uid_ana = self.registrar("Ana Pérez", "Alumno", ana)
        uid_luis = self.registrar("Luis Gómez", "Maestro", luis)
        self.registrar("Carla Ruiz", "Prestador de servicio", carla)
        self.assertEqual(self.contar_usuarios(), 3)
        self.assertEqual(self.vdb.contar_vectores(), 15)

        # Entradas de la mañana.
        r = self.acceso(ana, "Entrada", DIA.replace(hour=8, minute=0))
        self.assertRespuesta(r, True, "ACCESO_REGISTRADO")
        self.assertEqual(r["mensaje"], "Entrada registrada: Ana Pérez - Alumno - 08:00 AM")
        self.assertEqual(r["usuario"]["id"], uid_ana)
        self.assertTrue(self.acceso(luis, "Entrada", DIA.replace(hour=8, minute=15))["ok"])
        r = self.acceso(carla, "Entrada", DIA.replace(hour=9))
        self.assertEqual(r["usuario"]["rol"], "Prestador de servicio")

        # Un rostro desconocido es rechazado y no deja huella en la bitácora.
        logs_antes = self.contar_logs()
        r = self.svc.registrar_acceso(rostro_desconocido(self.rng), "Entrada", fecha_hora=DIA)
        self.assertRespuesta(r, False, "ROSTRO_DESCONOCIDO")
        self.assertEqual(self.contar_logs(), logs_antes)

        # Salidas de la tarde.
        r = self.acceso(ana, "Salida", DIA.replace(hour=14))
        self.assertEqual(r["mensaje"], "Salida registrada: Ana Pérez - Alumno - 02:00 PM")
        self.acceso(luis, "Salida", DIA.replace(hour=15, minute=30))

        # Vista diaria.
        r = self.svc.obtener_registros_del_dia(DIA_TXT)
        self.assertRespuesta(r, True, "REGISTROS_OBTENIDOS")
        self.assertEqual(r["total"], 5)
        self.assertEqual(
            [(x["nombre_completo"], x["tipo"], x["hora"]) for x in r["registros"]],
            [
                ("Ana Pérez", "Entrada", "08:00 AM"),
                ("Luis Gómez", "Entrada", "08:15 AM"),
                ("Carla Ruiz", "Entrada", "09:00 AM"),
                ("Ana Pérez", "Salida", "02:00 PM"),
                ("Luis Gómez", "Salida", "03:30 PM"),
            ],
        )

        # Baja de un usuario: desaparece de ambas bases y deja de reconocerse.
        r = self.svc.eliminar_usuario(uid_luis)
        self.assertRespuesta(r, True, "USUARIO_ELIMINADO")
        self.assertEqual(self.svc.obtener_registros_del_dia(DIA_TXT)["total"], 3)
        r = self.acceso(luis, "Entrada", DIA.replace(hour=16))
        self.assertRespuesta(r, False, "ROSTRO_DESCONOCIDO")
        self.assertTrue(self.acceso(ana, "Entrada", DIA.replace(hour=16))["ok"])

        self.assertTrue(self.svc.verificar_consistencia()["consistente"])


# ---------------------------------------------------------------------------
# 2. Registro de usuarios y consistencia entre bases
# ---------------------------------------------------------------------------
class TestRegistroUsuario(BaseConBasesTemporales):
    def test_registro_exitoso_vincula_ambas_bases_con_el_mismo_uuid(self) -> None:
        persona = crear_persona(self.rng)
        r = self.svc.registrar_nuevo_usuario("  Rodrigo   Santana Gómez ", "alumno", persona.embeddings)
        self.assertRespuesta(r, True, "USUARIO_REGISTRADO")
        usuario = r["usuario"]
        self.assertEqual(usuario["nombre_completo"], "Rodrigo Santana Gómez")  # espacios normalizados
        self.assertEqual(usuario["rol"], "Alumno")
        self.assertEqual(usuario["id"], str(__import__("uuid").UUID(usuario["id"])))  # UUID válido
        self.assertEqual(self.contar_usuarios(), 1)
        self.assertEqual(self.vdb.contar_vectores(usuario["id"]), 5)
        self.assertEqual(self.vdb.listar_ids_usuarios(), {usuario["id"]})

    def test_acepta_los_cinco_roles(self) -> None:
        self.assertEqual(len(ROLES), 5)
        for i, rol in enumerate(ROLES):
            with self.subTest(rol=rol):
                r = self.svc.registrar_nuevo_usuario(f"Persona {i}", rol, crear_persona(self.rng).embeddings)
                self.assertRespuesta(r, True, "USUARIO_REGISTRADO")
                self.assertEqual(r["usuario"]["rol"], rol)
        r = self.svc.registrar_nuevo_usuario("Con Enum", dm.RolUsuario.BECARIO, crear_persona(self.rng).embeddings)
        self.assertTrue(r["ok"])

    def test_acepta_embeddings_como_diccionario_por_pose(self) -> None:
        persona = crear_persona(self.rng)
        por_pose = dict(zip(["Frente", "izquierda", dm.PoseFacial.DERECHA, "arriba", "abajo"], persona.embeddings))
        r = self.svc.registrar_nuevo_usuario("Con Diccionario", "Maestro", por_pose)
        self.assertRespuesta(r, True, "USUARIO_REGISTRADO")
        self.assertEqual(self.vdb.contar_vectores(), 5)

    def test_nombre_o_rol_invalidos_no_escriben_nada(self) -> None:
        emb = crear_persona(self.rng).embeddings
        for nombre, rol in [("", "Alumno"), ("   ", "Alumno"), (None, "Alumno"), ("Ana", "Jefe"), ("Ana", None)]:
            with self.subTest(nombre=nombre, rol=rol):
                r = self.svc.registrar_nuevo_usuario(nombre, rol, emb)  # type: ignore[arg-type]
                self.assertRespuesta(r, False, "DATOS_INVALIDOS")
        self.assertEqual(self.contar_usuarios(), 0)
        self.assertEqual(self.vdb.contar_vectores(), 0)

    def test_embeddings_invalidos_no_dejan_rastro_en_sqlite(self) -> None:
        emb = crear_persona(self.rng).embeddings
        con_nan = emb.copy()
        con_nan[0, 0] = np.nan
        con_nulo = emb.copy()
        con_nulo[2] = 0.0
        poses = ["frente", "izquierda", "derecha", "arriba", "abajo"]
        casos = {
            "solo 4 vectores": emb[:4],
            "contiene NaN": con_nan,
            "vector nulo": con_nulo,
            "diccionario incompleto": dict(zip(poses[:3], emb[:3])),
            "pose inexistente": dict(zip(["nariz"] + poses[1:], emb)),
            "dimensiones mezcladas": {**dict(zip(poses, emb)), "abajo": np.ones(128)},
        }
        for nombre, embeddings in casos.items():
            with self.subTest(caso=nombre):
                r = self.svc.registrar_nuevo_usuario("Inválido", "Alumno", embeddings)
                self.assertRespuesta(r, False, "DATOS_INVALIDOS")
        self.assertEqual(self.contar_usuarios(), 0)
        self.assertEqual(self.vdb.contar_vectores(), 0)

    def test_dimension_distinta_a_la_de_la_coleccion_se_rechaza(self) -> None:
        self.registrar("Primero", "Alumno", crear_persona(self.rng))  # fija la dimensión en 512
        vectores_128 = self.rng.normal(size=(5, 128))
        r = self.svc.registrar_nuevo_usuario("Otro Modelo", "Alumno", vectores_128)
        self.assertRespuesta(r, False, "ERROR_BASE_VECTORIAL")
        self.assertEqual(self.contar_usuarios(), 1)  # el usuario no quedó en SQLite
        self.assertEqual(self.vdb.contar_vectores(), 5)

    def test_si_falla_chromadb_se_revierte_el_usuario_en_sqlite(self) -> None:
        with mock.patch.object(self.vdb, "guardar_embeddings", side_effect=dm.VectorDBError("chroma caído")):
            r = self.svc.registrar_nuevo_usuario("Fallo Chroma", "Maestro", crear_persona(self.rng).embeddings)
        self.assertRespuesta(r, False, "ERROR_BASE_VECTORIAL")
        self.assertNotIn("chroma caído", r["mensaje"])  # el detalle técnico no se muestra al usuario
        self.assertIn("chroma caído", r["detalle"])
        self.assertEqual(self.contar_usuarios(), 0)

    def test_si_falla_el_commit_de_sqlite_se_eliminan_los_vectores_guardados(self) -> None:
        def commit_falla(_session: Session) -> None:
            raise OperationalError("COMMIT", {}, Exception("disco lleno"))

        event.listen(Session, "before_commit", commit_falla)
        try:
            r = self.svc.registrar_nuevo_usuario("Fallo Commit", "Becario", crear_persona(self.rng).embeddings)
        finally:
            event.remove(Session, "before_commit", commit_falla)
        self.assertRespuesta(r, False, "ERROR_BASE_RELACIONAL")
        self.assertEqual(self.contar_usuarios(), 0)
        self.assertEqual(self.vdb.contar_vectores(), 0)  # compensación: no quedan huérfanos
        self.assertTrue(self.svc.verificar_consistencia()["consistente"])


# ---------------------------------------------------------------------------
# 3. Acceso de usuarios conocidos y rechazo de desconocidos
# ---------------------------------------------------------------------------
class TestAcceso(BaseConBasesTemporales):
    def test_entrada_de_usuario_conocido_devuelve_el_mensaje_para_la_gui(self) -> None:
        persona = crear_persona(self.rng)
        uid = self.registrar("Rodrigo Santana Gómez", "Alumno", persona)
        r = self.acceso(persona, "Entrada", DIA.replace(hour=8, minute=30))
        self.assertRespuesta(r, True, "ACCESO_REGISTRADO")
        self.assertEqual(r["mensaje"], "Entrada registrada: Rodrigo Santana Gómez - Alumno - 08:30 AM")
        self.assertEqual(r["usuario"], {"id": uid, "nombre_completo": "Rodrigo Santana Gómez", "rol": "Alumno"})
        self.assertEqual(r["registro"]["tipo"], "Entrada")
        self.assertEqual(r["registro"]["fecha_hora"], "2026-11-22T08:30:00")
        self.assertEqual(r["registro"]["hora"], "08:30 AM")
        self.assertGreater(r["similitud"], 0.7)
        self.assertEqual(self.contar_logs(), 1)

    def test_formato_de_hora_independiente_del_idioma_del_sistema(self) -> None:
        persona = crear_persona(self.rng)
        self.registrar("Hora Prueba", "Alumno", persona)
        for hora, minuto, esperado in [(0, 10, "12:10 AM"), (12, 0, "12:00 PM"), (15, 5, "03:05 PM"), (23, 59, "11:59 PM")]:
            with self.subTest(hora=hora):
                r = self.acceso(persona, "Salida", DIA.replace(hour=hora, minute=minuto))
                self.assertTrue(r["mensaje"].startswith("Salida registrada: Hora Prueba - Alumno - "), r)
                self.assertTrue(r["mensaje"].endswith(esperado), r["mensaje"])

    def test_identifica_a_cada_persona_entre_varios_usuarios(self) -> None:
        personas = [crear_persona(self.rng) for _ in range(10)]
        uids = [self.registrar(f"Usuario {i}", ROLES[i % 5], p) for i, p in enumerate(personas)]
        for intento in range(3):
            for i, persona in enumerate(personas):
                with self.subTest(persona=i, intento=intento):
                    r = self.acceso(persona, "Entrada", DIA.replace(hour=8, minute=intento))
                    self.assertTrue(r["ok"], r)
                    self.assertEqual(r["usuario"]["id"], uids[i])
        self.assertEqual(self.contar_logs(), 30)

    def test_rostro_desconocido_es_rechazado_sin_escribir_en_la_bitacora(self) -> None:
        self.registrar("Registrado", "Alumno", crear_persona(self.rng))
        r = self.svc.registrar_acceso(rostro_desconocido(self.rng), "Entrada")
        self.assertRespuesta(r, False, "ROSTRO_DESCONOCIDO")
        self.assertLess(r["similitud"], 0.3)
        self.assertNotIn("usuario", r)
        self.assertEqual(self.contar_logs(), 0)

    def test_base_vacia_rechaza_sin_error(self) -> None:
        r = self.svc.registrar_acceso(rostro_desconocido(self.rng), "Entrada")
        self.assertRespuesta(r, False, "ROSTRO_DESCONOCIDO")
        self.assertEqual(r["similitud"], 0.0)

    def test_umbral_de_similitud_personalizado(self) -> None:
        persona = crear_persona(self.rng)
        self.registrar("Estricto", "Alumno", persona)
        estricto = dm.AsistenciaService(self.rdb, self.vdb, umbral_similitud=0.99)
        # Una foto nueva (similitud ≈ 0.94) no alcanza 0.99...
        r = self.acceso(persona, "Entrada", DIA, svc=estricto)
        self.assertRespuesta(r, False, "ROSTRO_DESCONOCIDO")
        self.assertGreater(r["similitud"], 0.8)  # se informa la similitud real
        # ...pero un vector idéntico a uno registrado (similitud = 1.0) sí.
        r = estricto.registrar_acceso(persona.embeddings[0], "Entrada", fecha_hora=DIA)
        self.assertRespuesta(r, True, "ACCESO_REGISTRADO")

    def test_tipo_de_acceso_o_embedding_invalidos(self) -> None:
        persona = crear_persona(self.rng)
        self.registrar("Valido", "Alumno", persona)
        foto = persona.foto(self.rng)
        con_nan = foto.copy()
        con_nan[0] = np.nan
        casos = {
            "tipo inexistente": (foto, "Almuerzo"),
            "tipo None": (foto, None),
            "embedding con NaN": (con_nan, "Entrada"),
            "embedding vacío": ([], "Entrada"),
            "embedding 2-D": (np.ones((2, DIM)), "Entrada"),
        }
        for nombre, (embedding, tipo) in casos.items():
            with self.subTest(caso=nombre):
                r = self.svc.registrar_acceso(embedding, tipo)  # type: ignore[arg-type]
                self.assertRespuesta(r, False, "DATOS_INVALIDOS")
        self.assertEqual(self.contar_logs(), 0)

    def test_embedding_de_otra_dimension_devuelve_error_vectorial(self) -> None:
        self.registrar("Valido", "Alumno", crear_persona(self.rng))
        r = self.svc.registrar_acceso(self.rng.normal(size=128), "Entrada")
        self.assertRespuesta(r, False, "ERROR_BASE_VECTORIAL")

    def test_vectores_huerfanos_se_reportan_como_inconsistencia(self) -> None:
        fantasma = crear_persona(self.rng)
        self.vdb.guardar_embeddings(generar_uuid(), fantasma.embeddings)  # vectores sin usuario en SQLite
        r = self.acceso(fantasma, "Entrada", DIA)
        self.assertRespuesta(r, False, "INCONSISTENCIA_DATOS")
        self.assertEqual(self.contar_logs(), 0)


# ---------------------------------------------------------------------------
# 4. Consulta diaria
# ---------------------------------------------------------------------------
class TestConsultaDiaria(BaseConBasesTemporales):
    def setUp(self) -> None:
        super().setUp()
        self.ana = crear_persona(self.rng)
        self.luis = crear_persona(self.rng)
        self.registrar("Ana Pérez", "Alumno", self.ana)
        self.registrar("Luis Gómez", "Maestro", self.luis)
        # Dos accesos fuera del día consultado y cuatro dentro (incluidos los límites exactos).
        self.acceso(self.ana, "Entrada", datetime(2026, 11, 21, 23, 59, 59))
        self.acceso(self.luis, "Entrada", datetime(2026, 11, 22, 0, 0, 0))
        self.acceso(self.ana, "Entrada", datetime(2026, 11, 22, 8, 30))
        self.acceso(self.ana, "Salida", datetime(2026, 11, 22, 15, 5))
        self.acceso(self.luis, "Salida", datetime(2026, 11, 22, 23, 59, 59))
        self.acceso(self.ana, "Entrada", datetime(2026, 11, 23, 0, 0, 0))

    def test_incluye_solo_el_dia_pedido_en_orden_cronologico(self) -> None:
        r = self.svc.obtener_registros_del_dia(date(2026, 11, 22))
        self.assertRespuesta(r, True, "REGISTROS_OBTENIDOS")
        self.assertEqual((r["fecha"], r["total"], r["mensaje"]), (DIA_TXT, 4, "4 registros el 22/11/2026."))
        self.assertEqual([x["hora"] for x in r["registros"]], ["12:00 AM", "08:30 AM", "03:05 PM", "11:59 PM"])

    def test_cada_fila_trae_todo_lo_que_necesita_la_tabla(self) -> None:
        fila = self.svc.obtener_registros_del_dia(DIA_TXT)["registros"][1]
        self.assertEqual(
            set(fila), {"id_registro", "id_usuario", "nombre_completo", "rol", "tipo", "fecha_hora", "hora"}
        )
        self.assertEqual(fila["nombre_completo"], "Ana Pérez")
        self.assertEqual((fila["rol"], fila["tipo"]), ("Alumno", "Entrada"))
        self.assertEqual(fila["fecha_hora"], "2026-11-22T08:30:00")

    def test_orden_inverso(self) -> None:
        r = self.svc.obtener_registros_del_dia(DIA_TXT, mas_recientes_primero=True)
        self.assertEqual([x["hora"] for x in r["registros"]], ["11:59 PM", "03:05 PM", "08:30 AM", "12:00 AM"])

    def test_acepta_date_datetime_y_texto(self) -> None:
        for fecha in (date(2026, 11, 22), datetime(2026, 11, 22, 18, 45), "2026-11-22", " 2026-11-22 "):
            with self.subTest(fecha=fecha):
                self.assertEqual(self.svc.obtener_registros_del_dia(fecha)["total"], 4)

    def test_un_dia_sin_movimientos_no_es_un_error(self) -> None:
        r = self.svc.obtener_registros_del_dia("2030-01-01")
        self.assertRespuesta(r, True, "REGISTROS_OBTENIDOS")
        self.assertEqual((r["total"], r["registros"]), (0, []))
        self.assertEqual(r["mensaje"], "No hay registros el 01/01/2030.")
        self.assertEqual(self.svc.obtener_registros_del_dia("2026-11-21")["mensaje"], "1 registro el 21/11/2026.")

    def test_fechas_invalidas(self) -> None:
        for fecha in ("22/11/2026", "hola", "2026-13-40", "", 20261122, 3.5):
            with self.subTest(fecha=fecha):
                r = self.svc.obtener_registros_del_dia(fecha)  # type: ignore[arg-type]
                self.assertRespuesta(r, False, "DATOS_INVALIDOS")
                self.assertNotIn("registros", r)

    def test_sin_argumento_consulta_el_dia_de_hoy(self) -> None:
        self.svc.registrar_acceso(self.ana.foto(self.rng), "Entrada")  # ahora mismo
        r = self.svc.obtener_registros_del_dia()
        self.assertRespuesta(r, True, "REGISTROS_OBTENIDOS")
        self.assertEqual(r["fecha"], datetime.now().date().isoformat())
        self.assertGreaterEqual(r["total"], 1)


# ---------------------------------------------------------------------------
# 5. Eliminación y consistencia
# ---------------------------------------------------------------------------
class TestEliminacionYConsistencia(BaseConBasesTemporales):
    def test_eliminar_borra_usuario_logs_y_vectores(self) -> None:
        ana, luis = crear_persona(self.rng), crear_persona(self.rng)
        uid_ana = self.registrar("Ana Pérez", "Alumno", ana)
        self.registrar("Luis Gómez", "Maestro", luis)
        self.acceso(ana, "Entrada", DIA)
        self.acceso(ana, "Salida", DIA.replace(hour=14))
        self.acceso(luis, "Entrada", DIA)

        r = self.svc.eliminar_usuario(uid_ana)
        self.assertRespuesta(r, True, "USUARIO_ELIMINADO")
        self.assertEqual(r["vectores_eliminados"], 5)
        self.assertEqual(self.contar_usuarios(), 1)
        self.assertEqual(self.contar_logs(), 1)  # los logs de Ana se eliminaron en cascada
        self.assertEqual(self.vdb.contar_vectores(), 5)
        self.assertFalse(self.vdb.existe_usuario(uid_ana))

    def test_eliminar_inexistente_o_con_uuid_invalido(self) -> None:
        self.assertRespuesta(self.svc.eliminar_usuario(generar_uuid()), False, "USUARIO_NO_ENCONTRADO")
        self.assertRespuesta(self.svc.eliminar_usuario("no-es-un-uuid"), False, "DATOS_INVALIDOS")

    def test_si_falla_chromadb_al_eliminar_se_conserva_el_usuario(self) -> None:
        uid = self.registrar("Se Queda", "Alumno", crear_persona(self.rng))
        with mock.patch.object(self.vdb, "eliminar_embeddings", side_effect=dm.VectorDBError("x")):
            r = self.svc.eliminar_usuario(uid)
        self.assertRespuesta(r, False, "ERROR_BASE_VECTORIAL")
        self.assertEqual(self.contar_usuarios(), 1)
        self.assertEqual(self.vdb.contar_vectores(uid), 5)
        self.assertTrue(self.svc.verificar_consistencia()["consistente"])

    def test_verificar_detecta_y_repara_vectores_huerfanos(self) -> None:
        self.registrar("Normal", "Alumno", crear_persona(self.rng))
        huerfano = generar_uuid()
        self.vdb.guardar_embeddings(huerfano, crear_persona(self.rng).embeddings)
        sin_vectores = generar_uuid()
        with self.rdb.session_scope() as session:
            session.add(Usuario(id=sin_vectores, nombre_completo="Sin Vectores", rol="Maestro"))

        r = self.svc.verificar_consistencia()
        self.assertRespuesta(r, True, "CONSISTENCIA_VERIFICADA")
        self.assertFalse(r["consistente"])
        self.assertEqual(r["vectores_huerfanos"], [huerfano])
        self.assertEqual(r["usuarios_sin_vectores"], [sin_vectores])
        self.assertEqual(r["reparados"], 0)  # sin reparar=True no se modifica nada

        r = self.svc.verificar_consistencia(reparar=True)
        self.assertEqual(r["reparados"], 1)
        self.assertEqual(self.vdb.contar_vectores(huerfano), 0)
        # Los usuarios sin vectores no se tocan automáticamente.
        self.assertEqual(self.svc.verificar_consistencia()["usuarios_sin_vectores"], [sin_vectores])


# ---------------------------------------------------------------------------
# 6. Concurrencia con hilos
# ---------------------------------------------------------------------------
class TestConcurrencia(BaseConBasesTemporales):
    def test_registros_simultaneos_de_usuarios_distintos(self) -> None:
        n = 10
        personas = [crear_persona(self.rng) for _ in range(n)]  # los datos se generan ANTES de los hilos
        resultados: list[dict[str, Any] | None] = [None] * n

        def tarea(i: int) -> None:
            resultados[i] = self.svc.registrar_nuevo_usuario(f"Usuario {i}", ROLES[i % 5], personas[i].embeddings)

        self.assertEqual(ejecutar_en_hilos(tarea, n), [])
        self.assertTrue(all(r is not None and r["ok"] for r in resultados), resultados)
        self.assertEqual(len({r["usuario"]["id"] for r in resultados if r}), n)
        self.assertEqual(self.contar_usuarios(), n)
        self.assertEqual(self.vdb.contar_vectores(), 5 * n)
        self.assertTrue(self.svc.verificar_consistencia()["consistente"])

    def test_accesos_simultaneos_se_asignan_al_usuario_correcto(self) -> None:
        n, fotos_por_hilo = 8, 6
        personas = [crear_persona(self.rng) for _ in range(n)]
        uids = [self.registrar(f"Usuario {i}", ROLES[i % 5], p) for i, p in enumerate(personas)]
        fotos = [[p.foto(self.rng) for _ in range(fotos_por_hilo)] for p in personas]

        def tarea(i: int) -> None:
            for k, foto in enumerate(fotos[i]):
                tipo = "Entrada" if k % 2 == 0 else "Salida"
                r = self.svc.registrar_acceso(foto, tipo, fecha_hora=DIA.replace(hour=8, minute=k))
                exigir(r["ok"], f"acceso fallido: {r}")
                exigir(r["usuario"]["id"] == uids[i], f"confundió al usuario {i}: {r['usuario']}")

        self.assertEqual(ejecutar_en_hilos(tarea, n), [])
        self.assertEqual(self.contar_logs(), n * fotos_por_hilo)
        with self.rdb.session_scope() as session:
            por_usuario = dict(session.execute(select(Log.id_usuario, func.count(Log.id_registro)).group_by(Log.id_usuario)).all())
        self.assertEqual(por_usuario, {uid: fotos_por_hilo for uid in uids})
        self.assertEqual(self.svc.obtener_registros_del_dia(DIA_TXT)["total"], n * fotos_por_hilo)

    def test_lecturas_escrituras_y_registros_a_la_vez(self) -> None:
        """4 hilos fichan, 2 registran usuarios nuevos, 2 consultan el día y 1 audita."""
        existentes = [crear_persona(self.rng) for _ in range(4)]
        for i, p in enumerate(existentes):
            self.registrar(f"Existente {i}", "Alumno", p)
        nuevos = [[crear_persona(self.rng) for _ in range(2)] for _ in range(2)]  # 2 hilos x 2 usuarios
        fotos = [[p.foto(self.rng) for _ in range(5)] for p in existentes]

        def tarea(i: int) -> None:
            if i < 4:  # escritores de accesos
                for k, foto in enumerate(fotos[i]):
                    r = self.svc.registrar_acceso(foto, "Entrada", fecha_hora=DIA.replace(hour=9, minute=k))
                    exigir(r["ok"], f"acceso fallido: {r}")
            elif i < 6:  # registro de usuarios nuevos mientras otros fichan
                for j, persona in enumerate(nuevos[i - 4]):
                    r = self.svc.registrar_nuevo_usuario(f"Nuevo {i}-{j}", "Practicante", persona.embeddings)
                    exigir(r["ok"], f"registro fallido: {r}")
            elif i < 8:  # lectores de la vista diaria
                for _ in range(10):
                    r = self.svc.obtener_registros_del_dia(DIA_TXT)
                    exigir(r["ok"], f"consulta fallida: {r}")
                    exigir(all("nombre_completo" in fila for fila in r["registros"]), "fila incompleta")
            else:  # auditor: nunca debe ver un desfase, ni siquiera durante un registro en curso
                for _ in range(5):
                    r = self.svc.verificar_consistencia()
                    exigir(r["ok"] and r["consistente"], f"desfase transitorio: {r}")

        self.assertEqual(ejecutar_en_hilos(tarea, 9), [])
        self.assertEqual(self.contar_usuarios(), 8)
        self.assertEqual(self.vdb.contar_vectores(), 40)
        self.assertEqual(self.svc.obtener_registros_del_dia(DIA_TXT)["total"], 20)
        self.assertTrue(self.svc.verificar_consistencia()["consistente"])


# ---------------------------------------------------------------------------
# 7. Infraestructura: SQLite y ChromaDB
# ---------------------------------------------------------------------------
class TestInfraestructura(BaseConBasesTemporales):
    def test_sqlite_aplica_pragmas_y_llaves_foraneas(self) -> None:
        pragmas = self.rdb.get_pragmas()
        self.assertEqual(pragmas["foreign_keys"], 1)
        self.assertEqual(str(pragmas["journal_mode"]).lower(), "wal")
        self.assertTrue(self.rdb.check_health())
        with self.assertRaises(IntegrityError):  # un log no puede apuntar a un usuario inexistente
            with self.rdb.session_scope() as session:
                session.add(Log(id_usuario=generar_uuid(), tipo=dm.TipoAcceso.ENTRADA))

    def test_chromadb_persiste_y_close_libera_la_carpeta(self) -> None:
        persona = crear_persona(self.rng)
        uid = self.registrar("Persistente", "Alumno", persona)
        self.vdb.close()
        self.vdb.close()  # idempotente

        reabierta = dm.VectorDatabase(self.dir / "chroma_storage")
        self.addCleanup(reabierta.close)
        self.assertEqual(reabierta.contar_vectores(uid), 5)
        self.assertEqual(reabierta.dimension, DIM)
        r = reabierta.buscar_vecino_mas_cercano(persona.foto(self.rng))
        self.assertTrue(r.reconocido)
        self.assertEqual(r.id_usuario, uid)


# ---------------------------------------------------------------------------
# 8. API pública del paquete (funciones de módulo + singletons por variables de entorno)
# ---------------------------------------------------------------------------
class TestApiPublicaDelPaquete(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(SEED)
        self.dir = _crear_directorio_temporal()
        self.addCleanup(lambda: _borrar_directorio(self.dir))  # se ejecuta al final
        entorno = mock.patch.dict(
            os.environ,
            {
                "ASISTENCIA_DB_PATH": str(self.dir / "api.db"),
                "ASISTENCIA_CHROMA_PATH": str(self.dir / "api_chroma"),
            },
        )
        entorno.start()
        self.addCleanup(entorno.stop)
        dm.reset_servicio()
        self.addCleanup(dm.reset_servicio)  # cierra SQLite y ChromaDB (se ejecuta primero)

    def test_flujo_completo_con_las_funciones_del_paquete(self) -> None:
        ana = crear_persona(self.rng)
        r = dm.registrar_nuevo_usuario("Ana Pérez", dm.RolUsuario.ALUMNO, ana.embeddings)
        self.assertTrue(r["ok"], r)
        uid = r["usuario"]["id"]

        r = dm.registrar_acceso(ana.foto(self.rng), dm.TipoAcceso.ENTRADA)
        self.assertTrue(r["ok"], r)
        self.assertRegex(r["mensaje"], r"^Entrada registrada: Ana Pérez - Alumno - \d{2}:\d{2} (AM|PM)$")

        r = dm.registrar_acceso(rostro_desconocido(self.rng), "Entrada")
        self.assertEqual((r["ok"], r["codigo"]), (False, "ROSTRO_DESCONOCIDO"))

        r = dm.obtener_registros_del_dia()
        self.assertEqual((r["ok"], r["total"]), (True, 1))
        self.assertTrue(dm.verificar_consistencia()["consistente"])

        r = dm.eliminar_usuario(uid)
        self.assertTrue(r["ok"], r)
        self.assertEqual(dm.obtener_registros_del_dia()["total"], 0)
        # Los archivos se crearon en la carpeta temporal indicada por las variables de entorno.
        self.assertTrue((self.dir / "api.db").exists())
        self.assertTrue((self.dir / "api_chroma").is_dir())

    def test_los_datos_persisten_al_reiniciar_el_servicio(self) -> None:
        ana = crear_persona(self.rng)
        self.assertTrue(dm.registrar_nuevo_usuario("Ana Pérez", "Alumno", ana.embeddings)["ok"])
        dm.reset_servicio()  # equivale a cerrar y volver a abrir la aplicación
        r = dm.registrar_acceso(ana.foto(self.rng), "Entrada")
        self.assertTrue(r["ok"], r)
        self.assertIn("Ana Pérez", r["mensaje"])

    def test_si_no_se_pueden_abrir_las_bases_se_devuelve_error_sin_lanzar(self) -> None:
        os.environ["ASISTENCIA_DB_PATH"] = str(self.dir)  # una carpeta, no un archivo .db
        for r in (
            dm.registrar_acceso(rostro_desconocido(self.rng), "Entrada"),
            dm.obtener_registros_del_dia(),
            dm.verificar_consistencia(),
        ):
            self.assertEqual((r["ok"], r["codigo"]), (False, "ERROR_INICIALIZACION"))
            self.assertIn("detalle", r)


# ---------------------------------------------------------------------------
# Limpieza final
# ---------------------------------------------------------------------------
def tearDownModule() -> None:
    """Última revisión: cierra los singletons y elimina cualquier carpeta temporal pendiente."""
    dm.reset_servicio()
    for ruta in _DIRECTORIOS_TEMPORALES:
        if ruta.exists():
            _borrar_directorio(ruta)
    pendientes = [str(r) for r in _DIRECTORIOS_TEMPORALES if r.exists()]
    if pendientes:
        warnings.warn(f"No se pudieron eliminar estas carpetas temporales: {pendientes}")


if __name__ == "__main__":
    resultado = unittest.main(verbosity=2, exit=False).result
    quedan = [r for r in _DIRECTORIOS_TEMPORALES if r.exists()]
    print("\nDatos temporales eliminados." if not quedan else f"\nATENCIÓN: quedaron carpetas temporales: {quedan}")
    sys.exit(0 if resultado.wasSuccessful() and not quedan else 1)