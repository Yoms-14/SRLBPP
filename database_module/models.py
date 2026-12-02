"""
models.py
=========
Definición del modelo relacional del Módulo 2 (Bases de Datos).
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
    "Proyecto",
    "Usuario",
    "Log",
    "generar_uuid",
]


def generar_uuid() -> str:
    """Genera un identificador UUID v4 como cadena (36 caracteres)."""
    return str(uuid.uuid4())


class RolUsuario(str, enum.Enum):
    """Roles que puede tener un usuario del laboratorio."""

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
        """Convierte un texto (p. ej. el de un ComboBox) a ``RolUsuario``."""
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
        """Convierte un texto ("Entrada"/"Salida") a ``TipoAcceso``."""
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


class Base(DeclarativeBase):
    """Clase base declarativa de todas las tablas del módulo."""


class Proyecto(Base):
    """Proyecto del laboratorio al que pueden asignarse los usuarios."""

    __tablename__ = "proyectos"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=generar_uuid
    )
    nombre: Mapped[str] = mapped_column(String(150), nullable=False, unique=True)

    usuarios: Mapped[list["Usuario"]] = relationship(back_populates="proyecto")

    @validates("nombre")
    def _validar_nombre(self, _clave: str, valor: Any) -> str:
        if not isinstance(valor, str):
            raise ValueError("El nombre del proyecto debe ser texto.")
        limpio = " ".join(valor.split())
        if not limpio:
            raise ValueError("El nombre del proyecto no puede estar vacío.")
        if len(limpio) > 150:
            raise ValueError("El nombre del proyecto no puede exceder 150 caracteres.")
        return limpio

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "nombre": self.nombre,
        }


class Usuario(Base):
    """Usuario registrado en el laboratorio."""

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
    id_proyecto: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("proyectos.id", ondelete="SET NULL"),
        nullable=True,
    )

    proyecto: Mapped[Optional["Proyecto"]] = relationship(back_populates="usuarios")

    logs: Mapped[list["Log"]] = relationship(
        back_populates="usuario",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    @validates("nombre_completo")
    def _validar_nombre(self, _clave: str, valor: Any) -> str:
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
        if isinstance(valor, RolUsuario):
            return valor
        return RolUsuario.desde_texto(valor)

    def to_dict(self) -> dict[str, Any]:
        """Representación simple, serializable y segura para la capa de GUI."""
        return {
            "id": self.id,
            "nombre_completo": self.nombre_completo,
            "rol": self.rol.value,
            "id_proyecto": self.id_proyecto,
            "proyecto": self.proyecto.nombre if self.proyecto else "Sin asignar",
        }

    def __repr__(self) -> str:
        return (
            f"Usuario(id={self.id!r}, nombre_completo={self.nombre_completo!r}, "
            f"rol={self.rol.value if self.rol else None!r})"
        )


class Log(Base):
    """Registro de entrada o salida de un usuario del laboratorio."""

    __tablename__ = "logs"
    __table_args__ = (
        Index("ix_logs_fecha_hora", "fecha_hora"),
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

    @validates("tipo")
    def _validar_tipo(self, _clave: str, valor: Any) -> TipoAcceso:
        if isinstance(valor, TipoAcceso):
            return valor
        return TipoAcceso.desde_texto(valor)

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