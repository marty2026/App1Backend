from fastapi import FastAPI, HTTPException
from models import PropertyFeatures, PredictionResponse, HistoryEntry
from services import predict_price, get_model_info, add_history, get_history

app = FastAPI(title="Property Estimator Backend", version="1.0")


@app.post("/api/v1/predict", response_model=PredictionResponse)
async def predict(features: PropertyFeatures):
    try:
        price = await predict_price(features)
        # 保存历史
        add_history(features, price)
        return {"price": price}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"ML service unavailable: {str(e)}")

@app.get("/api/v1/history", response_model=list[HistoryEntry])
async def history(limit: int = 20):
    return get_history(limit)

@app.get("/api/v1/model-info")
async def model_info():
    try:
        return await get_model_info()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"ML service unavailable: {str(e)}")

@app.get("/health")
async def health():
    return {"status": "ok"}