import os
import sys
import uuid
import math
import traceback
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

from agents.orchestrator import OrchestratorAgent
from agents.processing import DataProcessingAgent

app = FastAPI(title="DataMind AI - Data Science Analyst Agent")

# Add CORS middleware to prevent "Failed to fetch" on deployed environments
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state manager (Session ID -> Session data)
session_storage: Dict[str, Dict[str, Any]] = {}

# Initialize agents
orchestrator = OrchestratorAgent()
processing_agent = DataProcessingAgent()

def sanitize_for_json(obj):
    """
    Recursively walk a Python object and replace NaN, Infinity, -Infinity, and numpy 
    types with JSON-safe equivalents. This is THE critical fix for 'Failed to fetch' errors:
    Python's json.dumps does not support NaN/Infinity, producing invalid JSON that 
    the browser's JSON.parse() rejects, causing fetch to appear to fail.
    """
    if obj is None:
        return None
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(item) for item in obj]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj

# Preload helper to scan command line arguments or default to mymoviedb.csv path
def preload_dataset():
    """Attempt to preload a dataset from CLI args or default path. Fully guarded so server never crashes."""
    try:
        file_path = None
        for i, arg in enumerate(sys.argv):
            if arg == "--file" and i + 1 < len(sys.argv):
                file_path = sys.argv[i + 1]
                break
                
        # Check platform-specific default paths
        if not file_path:
            possible_paths = [
                os.path.join(os.path.expanduser("~"), "Downloads", "mymoviedb.csv"),
                r"C:\Users\SHAID\Downloads\mymoviedb.csv",
            ]
            for p in possible_paths:
                if os.path.exists(p):
                    file_path = p
                    break
            
        if not file_path:
            print("[DataMind] No preload dataset found. Server starting without preloaded data.")
            return

        if not os.path.exists(file_path):
            print(f"[DataMind] Preload path not found: {file_path}")
            return
                
        print(f"[DataMind] Preloading dataset from: {file_path}")
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == ".csv":
            # Try with lineterminator first, fallback without it
            try:
                df = pd.read_csv(file_path, lineterminator='\n')
            except Exception:
                df = pd.read_csv(file_path)
        elif ext in [".xlsx", ".xls"]:
            df = pd.read_excel(file_path)
        else:
            print(f"[DataMind] Unsupported file format for preload: {ext}")
            return
                
        if df.empty:
            print("[DataMind] Preloaded file is empty.")
            return
            
        # Clean column names (strip trailing whitespace/newlines from CSV quirks)
        df.columns = [col.strip().rstrip('\r') for col in df.columns]
            
        session_storage["default_session"] = {
            "df": df,
            "original_df": df.copy(),
            "filename": os.path.basename(file_path)
        }
        print(f"[DataMind] Successfully preloaded {file_path} under session ID 'default_session'")
    except Exception as e:
        print(f"[DataMind] Failed to preload dataset (non-fatal): {e}")
        traceback.print_exc()

# Run preload in a guarded way — never crash the server
try:
    preload_dataset()
except Exception as e:
    print(f"[DataMind] Preload initialization error (non-fatal): {e}")

# Helper to verify and clean old storage to prevent memory leaks
def get_session_df(session_id: str) -> pd.DataFrame:
    if session_id not in session_storage or "df" not in session_storage[session_id]:
        raise HTTPException(status_code=400, detail="No active dataset session found. Please upload a dataset first.")
    return session_storage[session_id]["df"]

# Endpoint: Upload CSV or Excel file
@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...), session_id: Optional[str] = Form(None)):
    if not session_id or session_id == "null" or session_id == "undefined":
        session_id = str(uuid.uuid4())

    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    
    try:
        if ext == ".csv":
            try:
                df = pd.read_csv(file.file, lineterminator='\n')
            except Exception:
                file.file.seek(0)
                df = pd.read_csv(file.file)
        elif ext in [".xlsx", ".xls"]:
            try:
                df = pd.read_excel(file.file)
            except ImportError:
                raise HTTPException(
                    status_code=400, 
                    detail="Excel engine 'openpyxl' is missing on the server. Please install it or upload a .csv file instead."
                )
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format. Please upload a CSV or Excel file.")
            
        # Clean column names (strip trailing whitespace/newlines from CSV quirks)
        df.columns = [col.strip().rstrip('\r') for col in df.columns]

        if df.empty:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        # Generate summary schema details using processing agent
        summary = processing_agent.get_summary(df)
        preview_data = processing_agent.preview(df)

        # Save both original, active working copy, and profile cache
        session_storage[session_id] = {
            "df": df,
            "original_df": df.copy(),
            "filename": filename,
            "summary": summary,
            "preview": preview_data
        }

        return JSONResponse(content=sanitize_for_json({
            "success": True,
            "session_id": session_id,
            "filename": filename,
            "summary": summary,
            "preview": preview_data
        }))

    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to read dataset: {str(e)}")

# Endpoint: Check if there is an active preloaded dataset
@app.get("/api/active-session")
async def get_active_session():
    session_id = "default_session"
    if session_id in session_storage:
        session_data = session_storage[session_id]
        df = session_data["df"]
        
        # Lazily calculate and cache if not present
        if "summary" not in session_data:
            session_data["summary"] = processing_agent.get_summary(df)
        if "preview" not in session_data:
            session_data["preview"] = processing_agent.preview(df)
            
        return JSONResponse(content=sanitize_for_json({
            "active": True,
            "session_id": session_id,
            "filename": session_data["filename"],
            "summary": session_data["summary"],
            "preview": session_data["preview"]
        }))
    
    if session_storage:
        first_sid = list(session_storage.keys())[0]
        session_data = session_storage[first_sid]
        df = session_data["df"]
        
        # Lazily calculate and cache if not present
        if "summary" not in session_data:
            session_data["summary"] = processing_agent.get_summary(df)
        if "preview" not in session_data:
            session_data["preview"] = processing_agent.preview(df)
            
        return JSONResponse(content=sanitize_for_json({
            "active": True,
            "session_id": first_sid,
            "filename": session_data["filename"],
            "summary": session_data["summary"],
            "preview": session_data["preview"]
        }))
        
    return {"active": False}

# Request schema for chat
class ChatRequest(BaseModel):
    session_id: str
    query: str

# Endpoint: Multi-Agent Chat Analysis
@app.post("/api/chat")
async def chat_analysis(request: ChatRequest):
    session_id = request.session_id
    query = request.query
    
    df = get_session_df(session_id)
    
    try:
        # Run orchestrator
        response = orchestrator.process_query(session_id, df, query)
        
        # If the orchestrator updated the dataset (e.g. data cleaning)
        if "cleaned_df" in response:
            session_storage[session_id]["df"] = response["cleaned_df"]
            # Exclude raw pandas dataframe from API json response
            del response["cleaned_df"]
            
            # Re-generate schema metadata to inform front-end
            updated_df = session_storage[session_id]["df"]
            summary = processing_agent.get_summary(updated_df)
            preview_data = processing_agent.preview(updated_df)
            
            # Update profile cache
            session_storage[session_id]["summary"] = summary
            session_storage[session_id]["preview"] = preview_data
            
            response["updated_summary"] = summary
            response["updated_preview"] = preview_data
            
        return JSONResponse(content=sanitize_for_json(response))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Agent analysis failed: {str(e)}")

# Request schema for ML training
class MLTrainRequest(BaseModel):
    session_id: str
    target_col: str
    feature_cols: List[str]
    model_type: str = "random_forest"

# Endpoint: Train Machine Learning Model
@app.post("/api/train")
async def train_ml_model(request: MLTrainRequest):
    session_id = request.session_id
    df = get_session_df(session_id)
    
    # Run modeling pipeline on prediction agent
    result = orchestrator.prediction_agent.train_model(
        session_id=session_id,
        df=df,
        target_col=request.target_col,
        feature_cols=request.feature_cols,
        model_type=request.model_type
    )
    
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
        
    return JSONResponse(content=sanitize_for_json(result))

# Request schema for inference
class MLPredictRequest(BaseModel):
    session_id: str
    inputs: Dict[str, Any]

# Endpoint: Run ML inference on trained model
@app.post("/api/predict")
async def run_ml_prediction(request: MLPredictRequest):
    session_id = request.session_id
    
    # Call Prediction Agent's inference runner
    result = orchestrator.prediction_agent.run_inference(session_id, request.inputs)
    
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
        
    return JSONResponse(content=sanitize_for_json(result))

# Endpoint: Reset Working DataFrame back to raw file state
@app.post("/api/reset")
async def reset_dataset(data: Dict[str, str]):
    session_id = data.get("session_id")
    if not session_id or session_id not in session_storage:
        raise HTTPException(status_code=404, detail="No active session to reset.")
        
    original = session_storage[session_id]["original_df"].copy()
    session_storage[session_id]["df"] = original
    
    summary = processing_agent.get_summary(original)
    preview_data = processing_agent.preview(original)
    
    # Update profile cache
    session_storage[session_id]["summary"] = summary
    session_storage[session_id]["preview"] = preview_data
    
    return JSONResponse(content=sanitize_for_json({
        "success": True,
        "summary": summary,
        "preview": preview_data
    }))

# Health check endpoint for Render and diagnostics
@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "sessions": len(session_storage),
        "message": "DataMind AI is running"
    }

# Serve Frontend static assets
# Ensure the 'static' folder exists
os.makedirs("static", exist_ok=True)

# Route to serve landing dashboard page
@app.get("/")
async def get_dashboard():
    index_path = os.path.join("static", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return HTMLResponse("<h2>DataMind AI Static assets folder is being initialized. Please refresh in a moment!</h2>")

# Mount standard assets directory
app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    print(f"Launching DataMind AI Web Dashboard on http://127.0.0.1:{port}...")
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)

