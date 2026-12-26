"""
Firebase Firestore status and Cloud Storage artifact synchronization endpoints.
"""

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse

from api.core.security import limiter, require_admin_api_key
from api.firestore_client import fetch_prediction_records, get_firestore_status
from api.storage_client import (
    export_predictions_to_storage,
    get_storage_status,
    get_stored_file_for_download,
    list_storage_files,
    sync_local_models_to_storage,
)
from src.logger import logger

router = APIRouter()


@router.get("/firebase/status", tags=["Firebase"])
async def firebase_status():
    """Report live Cloud Firestore and Firebase Cloud Storage connectivity."""
    fs_status, st_status = await asyncio.gather(
        asyncio.to_thread(get_firestore_status),
        asyncio.to_thread(get_storage_status),
    )
    return {
        "firestore": fs_status,
        "storage": st_status,
    }


@router.get("/storage/status", tags=["Firebase Storage"])
async def storage_status():
    return await asyncio.to_thread(get_storage_status)


@router.get("/storage/models", tags=["Firebase Storage"])
@limiter.limit("30/minute")
async def list_models_in_storage(request: Request):
    files, status_info = await asyncio.gather(
        asyncio.to_thread(list_storage_files, "models/"),
        asyncio.to_thread(get_storage_status),
    )
    return {
        "count": len(files),
        "files": files,
        "bucket": status_info.get("bucket_name"),
        "mode": status_info.get("mode"),
    }


@router.post("/storage/sync-models", tags=["Firebase Storage"])
@limiter.limit("10/minute")
async def sync_models(
    request: Request,
    _: None = Depends(require_admin_api_key),
):
    try:
        return await asyncio.to_thread(sync_local_models_to_storage)
    except Exception as e:
        logger.error(f"Sync models failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model synchronization failed.",
        ) from e


@router.post("/storage/export-predictions", tags=["Firebase Storage"])
@limiter.limit("15/minute")
async def export_predictions(
    request: Request,
    _: None = Depends(require_admin_api_key),
):
    try:
        records = await asyncio.to_thread(fetch_prediction_records, 200)
        result = await asyncio.to_thread(export_predictions_to_storage, records)
        return {"status": "success", "exported": len(records), "storage": result}
    except Exception as e:
        logger.error(f"Export predictions failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Telemetry export failed.",
        ) from e


@router.get("/storage/download/{file_path:path}", tags=["Firebase Storage"])
@limiter.limit("30/minute")
async def download_stored_artifact(request: Request, file_path: str):
    try:
        target = await asyncio.to_thread(get_stored_file_for_download, file_path)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e

    if not target or not target.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Artifact not found in storage.",
        )

    return FileResponse(
        path=str(target),
        filename=target.name,
        media_type="application/octet-stream",
    )
