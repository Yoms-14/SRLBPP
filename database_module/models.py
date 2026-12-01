"""
models.py
=========
Definición del modelo relacional del Módulo 2 (Bases de Datos).

Contiene:
    * Enums públicos (``RolUsuario``, ``TipoAcceso``) importables por los
      módulos del Dev 1 y Dev 3 (por ejemplo, para llenar el ComboBox de roles).
    * Tablas SQLAlchemy ``Usuario`` y ``Log``.
    * ``Base``: clase declarativa que usa ``relational_db.py`` para crear las tablas.

Decisiones de diseño:
    * El ``id`` de ``Usuario`` es un UUID v4 (cadena de 36 caracteres) generado en
      Python. Ese mismo valor se usa como identificador en ChromaDB, de modo que
      ambas bases de datos quedan vinculadas de forma inequívoca.
    * Los Enums se guardan en SQLite con su **valor legible** (p. ej.
      "Prestador de servicio"), no con el nombre del miembro, y sin ENUM nativo
      (SQLite no lo soporta), por lo que se almacenan como VARCHAR.
    * ``fecha_hora`` usa la hora **local** del equipo (naive), porque el sistema
      corre en una sola máquina Windows 11 y la interfaz muestra la hora local.

Compatible con SQLAlchemy 2.0+ y Python 3.11+.
"""

import enum
import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import DateTime, Enum as SAEnum, ForeignKey, Index, Integer, String
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
    validates,
)

__all__ = [
    "Base",
    "RolUsuario",
    "TipoAcceso",
    "Usuario",
    "Log",
    "generar_uuid",
]


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def generar_uuid() -> str:
    """Genera un identificador UUID v4 como cadena (36 caracteres).

    Returns:
        str: UUID v4 en formato ``xxxxxxxx-xxxx-4xxx-xxxx-xxxxxxxxxxxx``.
    """
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Enums públicos
# ---------------------------------------------------------------------------
class RolUsuario(str, enum.Enum):
    """Roles que puede tener un usuario del laboratorio.

    Hereda de ``str`` para que sea serializable y comparable directamente
    con cadenas (``RolUsuario.ALUMNO == "Alumno"`` -> ``True``).
    """

    BECARIO = "Becario"
    PRACTICANTE = "Practicante"
    PRESTADOR_DE_SERVICIO = "Prestador de servicio"
    ALUMNO = "Alumno"
    MAESTRO = "Maestro"

    @classmethod
    def valores(cls) -> list[str]:
        """Lista de textos legibles, ideal para poblar un ComboBox en la GUI."""
        return [rol.value for rol in cls]

    @classmethod
    def desde_texto(cls, texto: str) -> "RolUsuario":
        """Convierte un texto (p. ej. el de un ComboBox) a ``RolUsuario``.

        La comparación ignora mayúsculas/minúsculas y espacios en los extremos.

        Args:
            texto: Valor legible del rol, como "Alumno" o "prestador de servicio".

        Returns:
            RolUsuario: Miembro del Enum correspondiente.

        Raises:
            ValueError: Si el texto no corresponde a ningún rol válido.
        """
        if not isinstance(texto, str):
            raise ValueError(
                f"El rol debe ser texto, se recibió {type(texto).__name__}."
            )
        buscado = texto.strip().casefold()
        for rol in cls:
            if rol.value.casefold() == buscado:
                return rol
        raise ValueError(
            f"Rol inválido: '{texto}'. Valores permitidos: {', '.join(cls.valores())}."
        )


class TipoAcceso(str, enum.Enum):
    """Tipo de movimiento registrado en la bitácora."""

    ENTRADA = "Entrada"
    SALIDA = "Salida"

    @classmethod
    def valores(cls) -> list[str]:
        """Lista de textos legibles de los tipos de acceso."""
        return [tipo.value for tipo in cls]

    @classmethod
    def desde_texto(cls, texto: str) -> "TipoAcceso":
        """Convierte un texto ("Entrada"/"Salida") a ``TipoAcceso``.

        Args:
            texto: Valor legible del tipo de acceso.

        Returns:
            TipoAcceso: Miembro del Enum correspondiente.

        Raises:
            ValueError: Si el texto no corresponde a un tipo válido.
        """
        if not isinstance(texto, str):
            raise ValueError(
                f"El tipo de acceso debe ser texto, se recibió {type(texto).__name__}."
            )
        buscado = texto.strip().casefold()
        for tipo in cls:
            if tipo.value.casefold() == buscado:
                return tipo
        raise ValueError(
            f"Tipo de acceso inválido: '{texto}'. "
            f"Valores permitidos: {', '.join(cls.valores())}."
        )


def _valores_enum(enum_cls: type[enum.Enum]) -> list[str]:
    """Callback para que SQLAlchemy persista el *valor* del Enum y no su nombre."""
    return [miembro.value for miembro in enum_cls]


# ---------------------------------------------------------------------------
# Base declarativa
# ---------------------------------------------------------------------------
class Base(DeclarativeBase):
    """Clase base declarativa de todas las tablas del módulo."""


# ---------------------------------------------------------------------------
# Tablas
# ---------------------------------------------------------------------------
class Usuario(Base):
    """Usuario registrado en el laboratorio.

    Attributes:
        id: UUID v4 (PK). También es el identificador en ChromaDB.
        nombre_completo: Nombre completo del usuario.
        rol: Rol dentro del laboratorio (``RolUsuario``).
        logs: Registros de acceso asociados al usuario.
    """

    __tablename__ = "usuarios"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=generar_uuid
    )
    nombre_completo: Mapped[str] = mapped_column(String(150), nullable=False)
    rol: Mapped[RolUsuario] = mapped_column(
        SAEnum(
            RolUsuario,
            name="rol_usuario",
            native_enum=False,
            validate_strings=True,
            values_callable=_valores_enum,
        ),
        nullable=False,
    )

    logs: Mapped[list["Log"]] = relationship(
        back_populates="usuario",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    # -- Validaciones a nivel de modelo -------------------------------------
    @validates("nombre_completo")
    def _validar_nombre(self, _clave: str, valor: Any) -> str:
        """Normaliza espacios y rechaza nombres vacíos o de tipo incorrecto."""
        if not isinstance(valor, str):
            raise ValueError("El nombre completo debe ser texto.")
        limpio = " ".join(valor.split())
        if not limpio:
            raise ValueError("El nombre completo no puede estar vacío.")
        if len(limpio) > 150:
            raise ValueError("El nombre completo no puede exceder 150 caracteres.")
        return limpio

    @validates("rol")
    def _validar_rol(self, _clave: str, valor: Any) -> RolUsuario:
        """Acepta ``RolUsuario`` o su texto legible (p. ej. el del ComboBox)."""
        if isinstance(valor, RolUsuario):
            return valor
        return RolUsuario.desde_texto(valor)

    # -- Utilidades ---------------------------------------------------------
    def to_dict(self) -> dict[str, str]:
        """Representación simple, serializable y segura para la capa de GUI."""
        return {
            "id": self.id,
            "nombre_completo": self.nombre_completo,
            "rol": self.rol.value,
        }

    def __repr__(self) -> str:
        return (
            f"Usuario(id={self.id!r}, nombre_completo={self.nombre_completo!r}, "
            f"rol={self.rol.value if self.rol else None!r})"
        )


class Log(Base):
    """Registro de entrada o salida de un usuario del laboratorio.

    Attributes:
        id_registro: Entero autoincremental (PK).
        id_usuario: UUID del usuario (FK a ``usuarios.id``).
        tipo: Entrada o Salida (``TipoAcceso``).
        fecha_hora: Momento del registro (hora local).
        usuario: Objeto ``Usuario`` asociado.
    """

    __tablename__ = "logs"
    __table_args__ = (
        # Acelera la consulta de la "vista diaria" del laboratorio.
        Index("ix_logs_fecha_hora", "fecha_hora"),
        # Acelera el historial de un usuario ordenado por fecha.
        Index("ix_logs_usuario_fecha", "id_usuario", "fecha_hora"),
    )

    id_registro: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    id_usuario: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("usuarios.id", ondelete="CASCADE"),
        nullable=False,
    )
    tipo: Mapped[TipoAcceso] = mapped_column(
        SAEnum(
            TipoAcceso,
            name="tipo_acceso",
            native_enum=False,
            validate_strings=True,
            values_callable=_valores_enum,
        ),
        nullable=False,
    )
    fecha_hora: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.now
    )

    usuario: Mapped[Optional["Usuario"]] = relationship(back_populates="logs")

    # -- Validaciones a nivel de modelo -------------------------------------
    @validates("tipo")
    def _validar_tipo(self, _clave: str, valor: Any) -> TipoAcceso:
        """Acepta ``TipoAcceso`` o su texto legible ("Entrada"/"Salida")."""
        if isinstance(valor, TipoAcceso):
            return valor
        return TipoAcceso.desde_texto(valor)

    # -- Utilidades ---------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Representación simple y serializable del registro."""
        return {
            "id_registro": self.id_registro,
            "id_usuario": self.id_usuario,
            "tipo": self.tipo.value,
            "fecha_hora": self.fecha_hora.isoformat(timespec="seconds"),
        }

    def __repr__(self) -> str:
        return (
            f"Log(id_registro={self.id_registro!r}, id_usuario={self.id_usuario!r}, "
            f"tipo={self.tipo.value if self.tipo else None!r}, "
            f"fecha_hora={self.fecha_hora!r})"
        )