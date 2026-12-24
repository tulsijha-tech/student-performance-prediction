

from pathlib import Path
import pandas as pd
import requests
import zipfile
import io

DATA_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"

DATA_DIR = Path("data")
DATA_PATH = DATA_DIR / "student-mat.csv"


def load_data() -> pd.DataFrame:

    DATA_DIR.mkdir(exist_ok=True)

    if DATA_PATH.exists():
        print("Loading dataset from local folder...")
        return pd.read_csv(DATA_PATH)

    print("Downloading the UCI student performance dataset...")

    response = requests.get(DATA_URL, timeout=30)
    response.raise_for_status()

    outer_zip = zipfile.ZipFile(io.BytesIO(response.content))

    print("Outer ZIP contents:", outer_zip.namelist())

    csv_data = None

    for name in outer_zip.namelist():

        if name.lower().endswith("student-mat.csv"):
            csv_data = outer_zip.read(name)
            break

        if name.lower().endswith(".zip"):

            inner_data = outer_zip.read(name)

            with zipfile.ZipFile(io.BytesIO(inner_data)) as inner_zip:

                print("Inner ZIP contents:", inner_zip.namelist())

                for inner_name in inner_zip.namelist():

                    if inner_name.lower().endswith("student-mat.csv"):
                        csv_data = inner_zip.read(inner_name)
                        break

            if csv_data is not None:
                break

    if csv_data is None:
        raise FileNotFoundError(
            "student-mat.csv was not found in either ZIP archive."
        )

    df = pd.read_csv(io.BytesIO(csv_data), sep=";")

    df.to_csv(DATA_PATH, index=False)

    print("Dataset downloaded successfully!")
    print("Dataset shape:", df.shape)

    return df
