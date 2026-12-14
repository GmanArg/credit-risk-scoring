"""Excepciones propias del paquete."""


class CreditRiskError(Exception):
    """Error base de la aplicacion."""


class DataError(CreditRiskError):
    """Los datos no se pudieron obtener, leer o validar."""


class ModelNotFoundError(CreditRiskError):
    """No existe un modelo entrenado en la ruta indicada."""
