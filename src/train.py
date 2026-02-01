from sklearn.tree import DecisionTreeClassifier
import joblib
import os
from sklearn.metrics import accuracy_score
from data import load_students_data, preprocess_students_data, split_data

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
MODEL_PATH = os.path.join(MODEL_DIR, "students_model.pkl")


def fit_model(X_train, y_train, model_path: str = MODEL_PATH):
    """
    Train a Decision Tree Classifier and save the model to a file.
    Args:
        X_train (numpy.ndarray): Training features.
        y_train (numpy.ndarray): Training target values.
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    dt_classifier = DecisionTreeClassifier(max_depth=5, random_state=12)
    dt_classifier.fit(X_train, y_train)
    joblib.dump(dt_classifier, model_path)
    return dt_classifier

if __name__ == "__main__":
    # Load and preprocess students dataset
    df = load_students_data()
    X, y = preprocess_students_data(df, drop_id=True, encode=True, target_col="Addicted_Score")

    # Split and train
    X_train, X_test, y_train, y_test = split_data(X.values, y.values)
    model = fit_model(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Trained DecisionTree on students data. Test accuracy: {acc:.4f}")
    print(f"Model saved to: {MODEL_PATH}")