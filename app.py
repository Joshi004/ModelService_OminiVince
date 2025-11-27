"""
OmniVinci FastAPI Service
Provides REST API endpoints for omni-modal understanding
"""
import os
import logging
import shutil
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse, unquote
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import requests

import config
from model_manager import model_instance

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="OmniVinci Service",
    description="API for omni-modal understanding using NVIDIA OmniVinci model",
    version="1.0.0"
)


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    logger.info("Starting OmniVinci Service...")
    logger.info("Loading model (this may take a few minutes on first run)...")
    success = model_instance.load_model()
    if success:
        logger.info("Model loaded successfully!")
    else:
        logger.error("Failed to load model. Service may not function properly.")


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "service": "OmniVinci API",
        "status": "running",
        "model_loaded": model_instance.is_loaded
    }


@app.get("/status")
async def get_status():
    """Get detailed model status"""
    return model_instance.get_status()


def save_upload_file(upload_file: UploadFile, destination: Path) -> None:
    """Save uploaded file to disk"""
    try:
        with destination.open("wb") as buffer:
            shutil.copyfileobj(upload_file.file, buffer)
    finally:
        upload_file.file.close()


def validate_file_extension(filename: str, allowed_extensions: set) -> bool:
    """Check if file extension is allowed"""
    return Path(filename).suffix.lower() in allowed_extensions


def download_from_url(url: str, destination: Path) -> bool:
    """
    Download file from URL to destination
    
    Args:
        url: URL to download from
        destination: Path where file should be saved
        
    Returns:
        bool: True if successful, raises HTTPException otherwise
    """
    try:
        # Validate URL scheme
        parsed_url = urlparse(url)
        if parsed_url.scheme not in config.ALLOWED_URL_SCHEMES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid URL scheme. Allowed: {config.ALLOWED_URL_SCHEMES}"
            )
        
        # Download file with streaming to handle large files
        logger.info(f"Downloading from URL: {url}")
        response = requests.get(url, stream=True, timeout=config.DOWNLOAD_TIMEOUT)
        response.raise_for_status()
        
        # Check content length if available
        content_length = response.headers.get('content-length')
        if content_length and int(content_length) > config.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Max size: {config.MAX_FILE_SIZE / (1024*1024)} MB"
            )
        
        # Download and save file
        downloaded_size = 0
        with destination.open("wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded_size += len(chunk)
                    
                    # Check size during download
                    if downloaded_size > config.MAX_FILE_SIZE:
                        raise HTTPException(
                            status_code=400,
                            detail=f"File too large. Max size: {config.MAX_FILE_SIZE / (1024*1024)} MB"
                        )
        
        logger.info(f"Successfully downloaded {downloaded_size} bytes")
        return True
        
    except requests.exceptions.Timeout:
        raise HTTPException(status_code=408, detail="Download timeout")
    except requests.exceptions.ConnectionError:
        raise HTTPException(status_code=503, detail="Failed to connect to URL")
    except requests.exceptions.HTTPError as e:
        raise HTTPException(status_code=e.response.status_code, detail=f"HTTP error: {str(e)}")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error downloading from URL: {e}")
        raise HTTPException(status_code=500, detail=f"Download error: {str(e)}")


@app.post("/infer/image")
async def infer_image(
    file: UploadFile = File(None, description="Image file to process"),
    url: Optional[str] = Form(None, description="URL of image to process"),
    prompt: str = Form(..., description="Question or instruction about the image")
):
    """
    Process an image and return text response
    
    - **file**: Image file (jpg, png, bmp, webp) OR
    - **url**: URL to image file
    - **prompt**: Text prompt/question about the image
    """
    try:
        # Validate: must have file XOR url
        if not file and not url:
            raise HTTPException(status_code=400, detail="Must provide either 'file' or 'url'")
        if file and url:
            raise HTTPException(status_code=400, detail="Provide only 'file' OR 'url', not both")
        
        # Determine file path
        if url:
            # Extract filename from URL or generate one
            parsed_url = urlparse(url)
            filename = unquote(Path(parsed_url.path).name)
            if not filename:
                filename = "downloaded_image.jpg"
            
            file_path = config.UPLOAD_DIR / filename
            
            # Validate file extension
            if not validate_file_extension(filename, config.ALLOWED_IMAGE_EXTENSIONS):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid file type. Allowed: {config.ALLOWED_IMAGE_EXTENSIONS}"
                )
            
            # Download from URL
            download_from_url(url, file_path)
        else:
            # Handle uploaded file
            # Validate file extension
            if not validate_file_extension(file.filename, config.ALLOWED_IMAGE_EXTENSIONS):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid file type. Allowed: {config.ALLOWED_IMAGE_EXTENSIONS}"
                )
            
            # Check file size
            file.file.seek(0, 2)
            file_size = file.file.tell()
            file.file.seek(0)
            
            if file_size > config.MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=400,
                    detail=f"File too large. Max size: {config.MAX_FILE_SIZE / (1024*1024)} MB"
                )
            
            # Save uploaded file
            file_path = config.UPLOAD_DIR / file.filename
            save_upload_file(file, file_path)
        
        # Run inference
        result = model_instance.infer_image(str(file_path), prompt)
        
        # Clean up
        try:
            os.remove(file_path)
        except Exception as e:
            logger.warning(f"Failed to remove temporary file: {e}")
        
        if result.get("success"):
            return JSONResponse(content={
                "success": True,
                "response": result["response"],
                "prompt": prompt
            })
        else:
            raise HTTPException(status_code=500, detail=result.get("error", "Unknown error"))
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing image: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/infer/video")
async def infer_video(
    file: UploadFile = File(None, description="Video file to process"),
    url: Optional[str] = Form(None, description="URL of video to process"),
    prompt: str = Form(..., description="Question or instruction about the video")
):
    """
    Process a video (with audio) and return text response
    
    - **file**: Video file (mp4, avi, mov, mkv, webm) OR
    - **url**: URL to video file
    - **prompt**: Text prompt/question about the video
    """
    try:
        # Validate: must have file XOR url
        if not file and not url:
            raise HTTPException(status_code=400, detail="Must provide either 'file' or 'url'")
        if file and url:
            raise HTTPException(status_code=400, detail="Provide only 'file' OR 'url', not both")
        
        # Determine file path
        if url:
            # Extract filename from URL or generate one
            parsed_url = urlparse(url)
            filename = unquote(Path(parsed_url.path).name)
            if not filename:
                filename = "downloaded_video.mp4"
            
            file_path = config.UPLOAD_DIR / filename
            
            # Validate file extension
            if not validate_file_extension(filename, config.ALLOWED_VIDEO_EXTENSIONS):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid file type. Allowed: {config.ALLOWED_VIDEO_EXTENSIONS}"
                )
            
            # Download from URL
            download_from_url(url, file_path)
        else:
            # Handle uploaded file
            # Validate file extension
            if not validate_file_extension(file.filename, config.ALLOWED_VIDEO_EXTENSIONS):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid file type. Allowed: {config.ALLOWED_VIDEO_EXTENSIONS}"
                )
            
            # Check file size
            file.file.seek(0, 2)
            file_size = file.file.tell()
            file.file.seek(0)
            
            if file_size > config.MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=400,
                    detail=f"File too large. Max size: {config.MAX_FILE_SIZE / (1024*1024)} MB"
                )
            
            # Save uploaded file
            file_path = config.UPLOAD_DIR / file.filename
            save_upload_file(file, file_path)
        
        # Run inference
        result = model_instance.infer_video(str(file_path), prompt)
        
        # Clean up
        try:
            os.remove(file_path)
        except Exception as e:
            logger.warning(f"Failed to remove temporary file: {e}")
        
        if result.get("success"):
            return JSONResponse(content={
                "success": True,
                "response": result["response"],
                "prompt": prompt
            })
        else:
            raise HTTPException(status_code=500, detail=result.get("error", "Unknown error"))
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing video: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/infer/audio")
async def infer_audio(
    file: UploadFile = File(None, description="Audio file to process"),
    url: Optional[str] = Form(None, description="URL of audio to process"),
    prompt: str = Form(..., description="Question or instruction about the audio")
):
    """
    Process an audio file and return text response
    
    - **file**: Audio file (mp3, wav, flac, ogg, m4a) OR
    - **url**: URL to audio file
    - **prompt**: Text prompt/question about the audio
    """
    try:
        # Validate: must have file XOR url
        if not file and not url:
            raise HTTPException(status_code=400, detail="Must provide either 'file' or 'url'")
        if file and url:
            raise HTTPException(status_code=400, detail="Provide only 'file' OR 'url', not both")
        
        # Determine file path
        if url:
            # Extract filename from URL or generate one
            parsed_url = urlparse(url)
            filename = unquote(Path(parsed_url.path).name)
            if not filename:
                filename = "downloaded_audio.mp3"
            
            file_path = config.UPLOAD_DIR / filename
            
            # Validate file extension
            if not validate_file_extension(filename, config.ALLOWED_AUDIO_EXTENSIONS):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid file type. Allowed: {config.ALLOWED_AUDIO_EXTENSIONS}"
                )
            
            # Download from URL
            download_from_url(url, file_path)
        else:
            # Handle uploaded file
            # Validate file extension
            if not validate_file_extension(file.filename, config.ALLOWED_AUDIO_EXTENSIONS):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid file type. Allowed: {config.ALLOWED_AUDIO_EXTENSIONS}"
                )
            
            # Check file size
            file.file.seek(0, 2)
            file_size = file.file.tell()
            file.file.seek(0)
            
            if file_size > config.MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=400,
                    detail=f"File too large. Max size: {config.MAX_FILE_SIZE / (1024*1024)} MB"
                )
            
            # Save uploaded file
            file_path = config.UPLOAD_DIR / file.filename
            save_upload_file(file, file_path)
        
        # Run inference
        result = model_instance.infer_audio(str(file_path), prompt)
        
        # Clean up
        try:
            os.remove(file_path)
        except Exception as e:
            logger.warning(f"Failed to remove temporary file: {e}")
        
        if result.get("success"):
            return JSONResponse(content={
                "success": True,
                "response": result["response"],
                "prompt": prompt
            })
        else:
            raise HTTPException(status_code=500, detail=result.get("error", "Unknown error"))
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing audio: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=config.HOST,
        port=config.PORT,
        reload=False
    )

