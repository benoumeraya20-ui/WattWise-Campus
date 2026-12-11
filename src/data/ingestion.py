from io import BytesIO
from pathlib import Path

import pandas as pd

from src.data.validation import validate_energy_data

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def load_energy_file(file_name: str, file_content: bytes) -> pd.DataFrame:
    extension = Path(file_name).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file format. Supported formats: {supported}.")

    if not file_content:
        raise ValueError("The uploaded file is empty.")

    try:
        buffer = BytesIO(file_content)
        if extension == ".csv":
            try:
                data = pd.read_csv(buffer, encoding="utf-8-sig")
            except UnicodeDecodeError:
                buffer.seek(0)
                data = pd.read_csv(buffer, encoding="latin-1")
        elif extension == ".xlsx":
            data = pd.read_excel(buffer, engine="openpyxl")
        else:
            data = pd.read_excel(buffer, engine="xlrd")
    except Exception as exc:
        raise ValueError(f"Could not read the uploaded file: {exc}") from exc

    validated = validate_energy_data(data)
    return validated.sort_values(["timestamp", "building"]).reset_index(drop=True)
