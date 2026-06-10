import os
import shutil
import sys
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Ensure the root project directory is in the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from inference.councilInference import CouncilOrchestrator

app = FastAPI(
    title="PulmoCouncil API", 
    description="API for Respiratory AI Ensemble Prediction",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to the specific frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the orchestrator globally so models are only loaded once upon startup
orchestrator = CouncilOrchestrator()

@app.get("/")
def read_root():
    return {"message": "Welcome to the PulmoCouncil API. Go to /docs for testing."}

@app.post("/predict")
async def predict_audio(file: UploadFile = File(...)):
    if not file.filename.lower().endswith('.wav'):
        raise HTTPException(
            status_code=400, 
            detail="Invalid audio format. Please upload a .wav file."
        )

    # Create a temporary file to store the uploaded audio locally for librosa to load
    temp_file_path = f"temp_{file.filename}"
    
    try:
        # Save the file
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Run inference using the PulmoCouncil orchestrator
        result = orchestrator.run_inference(temp_file_path)
        
        # Check if the orchestrator returned an internal error
        if "error" in result:
             raise HTTPException(status_code=500, detail=result["error"])
             
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
    finally:
        # Clean up the temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
