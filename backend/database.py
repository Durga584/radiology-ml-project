"""
Legacy DB helpers.

Prefer importing from `backend.repository`.
"""

from backend.repository import init_db as create_table
from backend.repository import get_conn as create_connection
from backend.repository import insert_prediction


def save_prediction(filename, prediction, confidence=None):
    insert_prediction(filename=filename, prediction=str(prediction), confidence=confidence)