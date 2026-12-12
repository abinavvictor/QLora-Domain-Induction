"""Relational persistence layer supporting PostgreSQL and SQLite."""

from src.db.repository import DisputeRepository, get_repository

__all__ = ["DisputeRepository", "get_repository"]
