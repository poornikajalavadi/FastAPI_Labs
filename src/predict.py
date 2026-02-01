import joblib
import pandas as pd
from data import preprocess_students_data


def predict_students(payload: dict) -> int:
    """
    Predict Addicted_Score for a single student record provided as a dict.

    Approach:
    - Load the trained students model (`model/students_model.pkl`).
    - Load the original CSV and fit LabelEncoders on categorical columns to ensure
      consistent encoding.
    - Transform the incoming payload to match training feature columns and
      return the integer prediction.
    """
    model = joblib.load("../model/students_model.pkl")

    # load training data to get encoders and feature ordering
    train_df = pd.read_csv("Students Social Media Addiction.csv")
    X_train, _ = preprocess_students_data(train_df, drop_id=True, encode=False, target_col="Addicted_Score")

    # identify categorical columns from training features
    cat_cols = X_train.select_dtypes(include="object").columns.tolist()

    # fit label encoders
    encoders = {}
    for col in cat_cols:
        le = pd.factorize(X_train[col])[0]
        # using pandas.factorize to create mapping
        values = pd.Series(X_train[col].astype(str))
        uniques = values.drop_duplicates().tolist()
        mapping = {k: i for i, k in enumerate(uniques)}
        encoders[col] = mapping

    # construct input DataFrame with same columns
    input_df = pd.DataFrame([payload])

    # ensure all expected columns present
    for col in X_train.columns:
        if col not in input_df.columns:
            input_df[col] = None

    # encode categorical columns using mapping (unknowns -> -1)
    for col, mapping in encoders.items():
        input_df[col] = input_df[col].astype(str).map(mapping).fillna(-1).astype(int)

    # for numeric columns, coerce types
    numeric_cols = [c for c in X_train.columns if c not in cat_cols]
    for col in numeric_cols:
        input_df[col] = pd.to_numeric(input_df[col], errors='coerce')

    # order columns same as training
    input_features = input_df[X_train.columns]

    y_pred = model.predict(input_features.values)
    return int(y_pred[0])

