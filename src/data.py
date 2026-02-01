from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def split_data(X, y, test_size: float = 0.3, random_state: int = 12):
    """
    Split features and target into training and testing sets.

    Args:
        X (array-like): Feature matrix (numpy array or pandas DataFrame).
        y (array-like): Target vector.
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Seed used by the random number generator.

    Returns:
        X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    return X_train, X_test, y_train, y_test



def load_students_data(csv_path: str | None = None) -> pd.DataFrame:
    """
    Load the "Students Social Media Addiction" dataset as a pandas DataFrame.

    Args:
        csv_path (str | None): Path to the CSV file. If None, assumes
            the CSV is in the same directory and named
            'Students Social Media Addiction.csv'.

    Returns:
        pd.DataFrame: Loaded dataframe.
    """
    if csv_path is None:
        csv_path = "Students Social Media Addiction.csv"
    df = pd.read_csv(csv_path)
    return df


def preprocess_students_data(df: pd.DataFrame, *, drop_id: bool = True, encode: bool = True, target_col: str = "Addicted_Score") -> tuple:
    """
    Basic preprocessing for the students dataset.

    Steps:
    - Optionally drop the `Student_ID` column.
    - Optionally label-encode object (categorical) columns.
    - Separate features and target (if `target_col` exists).

    Args:
        df (pd.DataFrame): Raw dataframe.
        drop_id (bool): Whether to drop `Student_ID`.
        encode (bool): Whether to label-encode categorical columns.
        target_col (str): Name of the target column to separate.

    Returns:
        (X, y): Tuple where X is a pd.DataFrame of features and y is a pd.Series or None.
    """
    df = df.copy()
    if drop_id and "Student_ID" in df.columns:
        df = df.drop(columns=["Student_ID"])

    if encode:
        cat_cols = df.select_dtypes(include="object").columns.tolist()
        le = LabelEncoder()
        for col in cat_cols:
            df[col] = le.fit_transform(df[col].astype(str))

    if target_col in df.columns:
        y = df[target_col]
        X = df.drop(columns=[target_col])
    else:
        X = df
        y = None

    return X, y