from fastapi import FastAPI, status, HTTPException
from pydantic import BaseModel
from predict import predict_students


app = FastAPI()

# New students prediction models
class StudentData(BaseModel):
    Age: int
    Gender: str
    Academic_Level: str
    Country: str
    Avg_Daily_Usage_Hours: float
    Most_Used_Platform: str
    Affects_Academic_Performance: str
    Sleep_Hours_Per_Night: float
    Mental_Health_Score: int
    Relationship_Status: str
    Conflicts_Over_Social_Media: int

class StudentResponse(BaseModel):
    Addicted_Score: int

@app.get("/", status_code=status.HTTP_200_OK)
async def health_ping():
    return {"status": "healthy"}

@app.post("/predict_students", response_model=StudentResponse)
async def predict_student(student: StudentData):
    try:
        payload = student.dict()
        pred = predict_students(payload)
        return StudentResponse(Addicted_Score=int(pred))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


    
