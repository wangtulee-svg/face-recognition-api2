"""
face-api.py - Face Recognition API with FastAPI
"""

import io
import pickle
import os
import logging
from typing import List, Optional
from datetime import datetime

from PIL import Image
import face_recognition
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from starlette.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ==================== CONFIGURATION ====================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==================== MODELS ====================
class FaceResponse(BaseModel):
    face_index: int
    name: str
    confidence: float
    location: dict

class RecognitionResponse(BaseModel):
    status: str
    faces_found: int
    faces: List[FaceResponse]
    processing_time: float

# ==================== APP SETUP ====================
app = FastAPI(
    title="Face Recognition API",
    description="API for recognizing faces in images",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== LOAD KNOWN FACES ====================
def load_known_faces():
    """ໂຫຼດຂໍ້ມູນໃບໜ້າທີ່ຮູ້ຈັກ"""
    if not os.path.exists('faces.p'):
        logger.warning("⚠️ ບໍ່ພົບໄຟລ໌ faces.p")
        return [], []
    
    try:
        with open('faces.p', 'rb') as f:
            names, encodings = pickle.load(f)
        logger.info(f"✅ ໂຫຼດຂໍ້ມູນສຳເລັດ: {len(names)} ຄົນ")
        return names, encodings
    except Exception as e:
        logger.error(f"❌ ຜິດພາດການໂຫຼດ: {str(e)}")
        return [], []

KNOWN_NAMES, KNOWN_ENCODINGS = load_known_faces()

# ==================== HELPERS ====================
def process_image(image_bytes: bytes) -> np.ndarray:
    """ແປງ bytes ເປັນ numpy array"""
    image = Image.open(io.BytesIO(image_bytes))
    image = image.convert('RGB')
    return np.array(image)

def recognize_faces(image_np: np.ndarray, tolerance: float = 0.6):
    """
    ຈຳແນກໃບໜ້າໃນຮູບ
    
    Returns:
        List of (name, confidence, location)
    """
    face_locations = face_recognition.face_locations(image_np)
    face_encodings = face_recognition.face_encodings(image_np, face_locations)
    
    results = []
    
    for face_encoding, face_location in zip(face_encodings, face_locations):
        if KNOWN_ENCODINGS:
            face_distances = face_recognition.face_distance(KNOWN_ENCODINGS, face_encoding)
            best_match_index = np.argmin(face_distances)
            confidence = float(1 - face_distances[best_match_index])  # 0-1
            
            if face_distances[best_match_index] <= tolerance:
                name = KNOWN_NAMES[best_match_index]
            else:
                name = "Unknown"
                confidence = 0.0
        else:
            name = "No known faces loaded"
            confidence = 0.0
        
        results.append({
            'name': name,
            'confidence': round(confidence * 100, 2),  # ເປັນ %
            'location': {
                'top': face_location[0],
                'right': face_location[1],
                'bottom': face_location[2],
                'left': face_location[3]
            }
        })
    
    return results

# ==================== ENDPOINTS ====================
@app.get("/")
async def root():
    """ກວດສອບວ່າ API ເຮັດວຽກບໍ່"""
    return {
        "message": "Face Recognition API is running! 🚀",
        "known_faces": KNOWN_NAMES,
        "total_faces": len(KNOWN_NAMES),
        "endpoints": {
            "/": "GET - Health check",
            "/faces_recognition": "POST - Recognize faces in image",
            "/faces_recognition/base64": "POST - Recognize faces from base64 image",
            "/health": "GET - Detailed health check"
        }
    }

@app.get("/health")
async def health_check():
    """ກວດສອບສຸຂະພາບຂອງ API"""
    return {
        "status": "healthy",
        "known_faces_count": len(KNOWN_NAMES),
        "known_faces": KNOWN_NAMES,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/faces_recognition", response_model=RecognitionResponse)
async def faces_recognition(
    image_upload: UploadFile = File(..., description="ຮູບທີ່ຕ້ອງການຈຳແນກໃບໜ້າ"),
    tolerance: float = 0.6
):
    """
    ຈຳແນກໃບໜ້າໃນຮູບທີ່ສົ່ງມາ
    
    - **image_upload**: ໄຟລ໌ຮູບ (jpeg, png, webp, etc.)
    - **tolerance**: ຄ່າຄວາມທົນທານ (0.4-0.8, default: 0.6)
    """
    start_time = datetime.now()
    
    try:
        # ອ່ານ ແລະ ປະມວນຜົນຮູບ
        data = await image_upload.read()
        if not data:
            raise HTTPException(status_code=400, detail="ບໍ່ມີຂໍ້ມູນຮູບ")
        
        image_np = process_image(data)
        
        # ຈຳແນກໃບໜ້າ
        results = recognize_faces(image_np, tolerance)
        
        # ຄິດໄລ່ເວລາ
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # ສ້າງ response
        response = {
            "status": "success",
            "faces_found": len(results),
            "faces": results,
            "processing_time": round(processing_time, 3)
        }
        
        logger.info(f"✅ ຈຳແນກສຳເລັດ: {len(results)} ໃບໜ້າ ໃນ {processing_time:.2f}s")
        return JSONResponse(content=jsonable_encoder(response))
        
    except Exception as e:
        logger.error(f"❌ ຜິດພາດ: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/faces_recognition/base64")
async def faces_recognition_base64(
    image_data: dict,
    tolerance: float = 0.6
):
    """
    ຈຳແນກໃບໜ້າຈາກ base64 image
    
    Request body:
    {
        "image": "base64_string_of_image"
    }
    """
    import base64
    
    try:
        # ແປງ base64 ເປັນ bytes
        image_bytes = base64.b64decode(image_data.get('image', ''))
        if not image_bytes:
            raise HTTPException(status_code=400, detail="ບໍ່ມີຂໍ້ມູນຮູບ")
        
        image_np = process_image(image_bytes)
        results = recognize_faces(image_np, tolerance)
        
        return {
            "status": "success",
            "faces_found": len(results),
            "faces": results
        }
        
    except Exception as e:
        logger.error(f"❌ ຜິດພາດ: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/faces_recognition/batch")
async def faces_recognition_batch(
    files: List[UploadFile] = File(...),
    tolerance: float = 0.6
):
    """
    ຈຳແນກໃບໜ້າໃນຫຼາຍຮູບພ້ອມກັນ
    """
    results = []
    
    for file in files:
        try:
            data = await file.read()
            image_np = process_image(data)
            face_results = recognize_faces(image_np, tolerance)
            
            results.append({
                "filename": file.filename,
                "faces_found": len(face_results),
                "faces": face_results
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": str(e)
            })
    
    return {
        "status": "success",
        "total_images": len(files),
        "results": results
    }

# ==================== RUN ====================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "face-api:app",
        host="0.0.0.0",
        port=5000,
        reload=True,
        log_level="info"
    )