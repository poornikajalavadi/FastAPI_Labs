# FastAPI Students Social Media Addiction Prediction Lab

This project is a FastAPI-based web service for predicting social media addiction among students using a machine learning model trained on a custom dataset.

## Features
- REST API built with FastAPI
- Machine learning model (DecisionTreeClassifier) trained on students' social media usage data
- Prediction endpoint: `/predict_students`
- Includes all code, dataset, model, and environment files

## Project Structure
- `src/` - Source code (API, data processing, model training, prediction logic)
- `model/` - Trained model files
- `fastapi_lab1_env/` - Python virtual environment (included by user request)
- `requirements.txt` - Python dependencies

## Usage
1. Clone the repository:
   ```sh
   git clone https://github.com/poornikajalavadi/FastAPI_Labs.git
   cd FastAPI_Labs
   ```
2. (Optional) Create and activate a virtual environment:
   ```sh
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install dependencies:
   ```sh
   pip install -r requirements.txt
   ```
4. Run the FastAPI server:
   ```sh
   uvicorn src.main:app --reload
   ```
5. Access the interactive API docs at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## Notes
- The virtual environment and model files are included in this repository as per user request.
- For best practices, consider adding a `.gitignore` to exclude large or system-specific files.

## License
This project is for educational purposes.
