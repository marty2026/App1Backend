import httpx
import os
from typing import List, Dict, Any
from datetime import datetime
from models import PropertyFeatures, HistoryEntry

ML_MODEL_URL = os.getenv("MODEL_URL", "http://localhost:8000")

# 内存存储历史（生产环境应使用数据库）
history_store: List[Dict[str, Any]] = []
history_id_counter = 1

async def predict_price(features: PropertyFeatures) -> float:
    """调用 ML 模型容器的 /predict 端点"""
    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.post(
            f"{ML_MODEL_URL}/predict",
            json=features.dict()
        )
        response.raise_for_status()
        data = response.json()
        return data["price"]

async def get_model_info() -> Dict[str, Any]:
    """获取模型系数和性能指标（代理）"""
    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(f"{ML_MODEL_URL}/model-info")
        response.raise_for_status()
        return response.json()

def add_history(features: PropertyFeatures, price: float) -> HistoryEntry:
    """保存预测记录到内存"""
    global history_id_counter
    entry = {
        "id": history_id_counter,
        "features": features.dict(),
        "price": price,
        "timestamp": datetime.utcnow().isoformat()
    }
    history_store.append(entry)
    history_id_counter += 1
    # 只保留最近 100 条
    if len(history_store) > 100:
        history_store.pop(0)
    return HistoryEntry(**entry)

def get_history(limit: int = 20) -> List[HistoryEntry]:
    """获取最近的历史记录"""
    recent = history_store[-limit:]
    return [HistoryEntry(**entry) for entry in recent]