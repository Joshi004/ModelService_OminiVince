# OmniVinci Service

A FastAPI-based REST API service for hosting NVIDIA's OmniVinci model, providing omni-modal understanding capabilities for vision, audio, and language.

## Features

- **Multi-modal Input**: Support for images, videos (with audio), and audio-only files
- **Text Output**: All responses are returned as text
- **Auto-download**: Model automatically downloads on first startup
- **REST API**: Easy-to-use HTTP endpoints
- **File Upload**: Direct file upload support for all media types

## Prerequisites

- Python 3.10+
- NVIDIA GPU (recommended for optimal performance)
- Sufficient disk space (~20GB for model files)

## Installation

1. **Activate the virtual environment**:
   ```bash
   source /home/naresh/venvs/omnivinci/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Service

### On SLURM Worker Node

1. **Allocate a GPU node**:
   ```bash
   salloc -p p_naresh --gres=gpu:1 --cpus-per-task=16 --mem=80G --time=02:00:00
   ```

2. **Activate environment and start service**:
   ```bash
   cd /home/naresh/omnivinci-service
   source /home/naresh/venvs/omnivinci/bin/activate
   python app.py
   ```
   
   Or use uvicorn directly:
   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8001
   ```

3. **From your local machine, create SSH tunnel**:
   ```bash
   ssh -L 8001:localhost:8001 user@worker-node
   ```

The service will be accessible at `http://localhost:8001` from your local machine.

## API Endpoints

### Health Check
```bash
GET /
```

Check if service is running and model is loaded.

**Example**:
```bash
curl http://localhost:8001/
```

### Model Status
```bash
GET /status
```

Get detailed model status and configuration.

**Example**:
```bash
curl http://localhost:8001/status
```

### Image Inference
```bash
POST /infer/image
```

Process an image and get text response.

**Parameters**:
- `file`: Image file (jpg, png, bmp, webp) **OR**
- `url`: URL to image file
- `prompt`: Text question/instruction about the image

**Example with file upload**:
```bash
curl -X POST http://localhost:8001/infer/image \
  -F "file=@/path/to/image.jpg" \
  -F "prompt=Describe this image in detail"
```

**Example with URL**:
```bash
curl -X POST http://localhost:8001/infer/image \
  -F "url=http://localhost:8080/images/photo.jpg" \
  -F "prompt=Describe this image in detail"
```

### Video Inference
```bash
POST /infer/video
```

Process a video (with audio) and get text response.

**Parameters**:
- `file`: Video file (mp4, avi, mov, mkv, webm) **OR**
- `url`: URL to video file
- `prompt`: Text question/instruction about the video

**Example with file upload**:
```bash
curl -X POST http://localhost:8001/infer/video \
  -F "file=@/home/naresh/datasets/videos/Bill-gates-thankyou.mp4" \
  -F "prompt=What is happening in this video?"
```

**Example with URL**:
```bash
curl -X POST http://localhost:8001/infer/video \
  -F "url=http://localhost:8080/videos/Bill-gates-thankyou.mp4" \
  -F "prompt=What is happening in this video?"
```

### Audio Inference
```bash
POST /infer/audio
```

Process an audio file and get text response.

**Parameters**:
- `file`: Audio file (mp3, wav, flac, ogg, m4a) **OR**
- `url`: URL to audio file
- `prompt`: Text question/instruction about the audio

**Example with file upload**:
```bash
curl -X POST http://localhost:8001/infer/audio \
  -F "file=@/path/to/audio.mp3" \
  -F "prompt=Transcribe and summarize this audio"
```

**Example with URL**:
```bash
curl -X POST http://localhost:8001/infer/audio \
  -F "url=http://localhost:8080/audio/recording.mp3" \
  -F "prompt=Transcribe and summarize this audio"
```

## Response Format

All inference endpoints return JSON responses:

**Success Response**:
```json
{
  "success": true,
  "response": "Model's text response...",
  "prompt": "Your original prompt"
}
```

**Error Response**:
```json
{
  "detail": "Error message"
}
```

## Configuration

Edit `config.py` to customize:

- `MODEL_PATH`: Local path for model storage (default: `/home/naresh/models/omnivinci/`)
- `PORT`: Service port (default: `8001`)
- `MAX_FILE_SIZE`: Maximum upload size (default: 500MB)
- `NUM_VIDEO_FRAMES`: Number of frames to process from videos (default: 128)
- `AUDIO_LENGTH`: Maximum audio length (default: "max_3600")
- `DOWNLOAD_TIMEOUT`: Timeout for URL downloads (default: 30 seconds)
- `ALLOWED_URL_SCHEMES`: Allowed URL schemes (default: http, https)

## URL Support

The service supports both **file uploads** and **URLs** for all media types (images, videos, audio).

### Using URLs

When using URLs, the service will:
1. Download the file from the provided URL
2. Validate file size and type
3. Process the media
4. Clean up downloaded files automatically

### URL Format

URLs must use http or https scheme:
```
http://localhost:8080/videos/video.mp4
https://example.com/images/photo.jpg
```

### Example Use Case

If you have a local HTTP server hosting your media files:
```bash
# Start a simple HTTP server in your videos directory
cd /home/naresh/datasets/videos
python3 -m http.server 8080

# Then use URLs to process videos
curl -X POST http://localhost:8001/infer/video \
  -F "url=http://localhost:8080/Bill-gates-thankyou.mp4" \
  -F "prompt=Describe this video"
```

This is more efficient than uploading large files, especially when the media is already on the local network.

## File Limits

- **Max file size**: 500 MB (configurable in `config.py`)
- **Supported image formats**: jpg, jpeg, png, bmp, webp
- **Supported video formats**: mp4, avi, mov, mkv, webm
- **Supported audio formats**: mp3, wav, flac, ogg, m4a

## Model Information

- **Model**: NVIDIA OmniVinci
- **Source**: [nvidia/omnivinci](https://huggingface.co/nvidia/omnivinci)
- **Capabilities**: Joint understanding of vision, audio, and language
- **License**: Apache 2.0

## Troubleshooting

### Model Download Issues
If the model fails to download automatically, manually download it:
```bash
huggingface-cli download nvidia/omnivinci --local-dir /home/naresh/models/omnivinci --local-dir-use-symlinks False
```

### GPU Memory Issues
If you encounter out-of-memory errors:
- Reduce `NUM_VIDEO_FRAMES` in `config.py`
- Use a node with more GPU memory
- Process smaller files

### Service Not Accessible
- Verify the service is running: `curl http://localhost:8001/`
- Check SSH tunnel is active
- Ensure port 8001 is not blocked by firewall

## API Documentation

When the service is running, visit `http://localhost:8001/docs` for interactive API documentation (Swagger UI).

## Examples with Python

### Using File Uploads

```python
import requests

# Image inference with file upload
with open('image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8001/infer/image',
        files={'file': f},
        data={'prompt': 'What objects are in this image?'}
    )
    print(response.json())

# Video inference with file upload
with open('video.mp4', 'rb') as f:
    response = requests.post(
        'http://localhost:8001/infer/video',
        files={'file': f},
        data={'prompt': 'Describe what is happening in this video'}
    )
    print(response.json())
```

### Using URLs

```python
import requests

# Image inference with URL
response = requests.post(
    'http://localhost:8001/infer/image',
    data={
        'url': 'http://localhost:8080/images/photo.jpg',
        'prompt': 'What objects are in this image?'
    }
)
print(response.json())

# Video inference with URL
response = requests.post(
    'http://localhost:8001/infer/video',
    data={
        'url': 'http://localhost:8080/videos/Bill-gates-thankyou.mp4',
        'prompt': 'Describe what is happening in this video'
    }
)
print(response.json())

# Audio inference with URL
response = requests.post(
    'http://localhost:8001/infer/audio',
    data={
        'url': 'http://localhost:8080/audio/recording.mp3',
        'prompt': 'Transcribe this audio'
    }
)
print(response.json())
```

## Notes

- First startup will take longer as the model downloads (~20GB)
- Inference time depends on input size and GPU performance
- The service uses the existing `omnivinci` virtual environment
- Temporary files are cleaned up automatically after processing

## License

This service wraps the OmniVinci model which is licensed under Apache 2.0.

