
# ==================================================
# LOAD DATA
# ==================================================

from pathlib import Path

@st.cache_data
def load_data():

    # Locate the dataset from the project folder
    data_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "Assignment-1_Data.csv"
    )

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}. "
            "Please check the filename and data folder."
        )

    # Read CSV while checking the complete columns
    df = pd.read_csv(
        data_path,
        sep=";",
        low_memory=False
    )

    return df


df = load_data()
