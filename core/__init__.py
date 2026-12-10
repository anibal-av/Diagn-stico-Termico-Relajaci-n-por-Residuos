"""Paquete núcleo para validación y resolución por Relajación por Residuos."""

from core.solver import resolver_relajacion_residuos
from core.validator import validar_sistema

__all__ = ["resolver_relajacion_residuos", "validar_sistema"]