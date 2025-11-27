"""
Model Manager for OmniVinci
Handles model loading, downloading, and inference
"""
import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any
import torch
from transformers import AutoProcessor, AutoModel, AutoConfig
from huggingface_hub import snapshot_download
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OmniVinciModel:
    """Manages OmniVinci model loading and inference"""
    
    def __init__(self):
        self.model = None
        self.processor = None
        self.generation_config = None
        self.is_loaded = False
        self.device = None
        
    def download_model(self) -> bool:
        """Download model from HuggingFace if not present"""
        try:
            logger.info(f"Checking for model at {config.MODEL_PATH}")
            
            # Check if model already exists
            model_files = ["config.json", "pytorch_model.bin", "model.safetensors"]
            has_model = any(
                os.path.exists(os.path.join(config.MODEL_PATH, f)) 
                for f in model_files
            )
            
            if not has_model:
                logger.info(f"Downloading model {config.MODEL_NAME}...")
                snapshot_download(
                    repo_id=config.MODEL_NAME,
                    local_dir=config.MODEL_PATH,
                    local_dir_use_symlinks=False,
                )
                logger.info("Model download completed")
            else:
                logger.info("Model already present, skipping download")
            
            return True
            
        except Exception as e:
            logger.error(f"Error downloading model: {e}")
            return False
    
    def load_model(self) -> bool:
        """Load the OmniVinci model"""
        try:
            if self.is_loaded:
                logger.info("Model already loaded")
                return True
            
            # Ensure model is downloaded
            if not self.download_model():
                return False
            
            logger.info("Loading model configuration...")
            config_obj = AutoConfig.from_pretrained(
                config.MODEL_PATH, 
                trust_remote_code=True
            )
            
            logger.info("Loading model...")
            self.model = AutoModel.from_pretrained(
                config.MODEL_PATH,
                trust_remote_code=True,
                torch_dtype=getattr(torch, config.TORCH_DTYPE),
                device_map=config.DEVICE
            )
            
            logger.info("Loading processor...")
            self.processor = AutoProcessor.from_pretrained(
                config.MODEL_PATH, 
                trust_remote_code=True
            )
            
            # Set generation config
            self.generation_config = self.model.default_generation_config
            self.generation_config.update(max_new_tokens=config.MAX_NEW_TOKENS)
            
            # Configure model and processor
            self.model.config.load_audio_in_video = config.LOAD_AUDIO_IN_VIDEO
            self.processor.config.load_audio_in_video = config.LOAD_AUDIO_IN_VIDEO
            self.model.config.num_video_frames = config.NUM_VIDEO_FRAMES
            self.processor.config.num_video_frames = config.NUM_VIDEO_FRAMES
            self.model.config.audio_chunk_length = config.AUDIO_LENGTH
            self.processor.config.audio_chunk_length = config.AUDIO_LENGTH
            
            # Store device for moving tensors
            self.device = next(self.model.parameters()).device
            
            self.is_loaded = True
            logger.info(f"Model loaded successfully on device: {self.device}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            self.is_loaded = False
            return False
    
    def infer_image(self, image_path: str, prompt: str) -> Dict[str, Any]:
        """Run inference on an image"""
        try:
            if not self.is_loaded:
                return {"error": "Model not loaded"}
            
            conversation = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt}
                ]
            }]
            
            text = self.processor.apply_chat_template(
                conversation, 
                tokenize=False, 
                add_generation_prompt=True
            )
            
            inputs = self.processor([text])
            
            # Move inputs to the same device as model
            input_ids = inputs.input_ids.to(self.device)
            media = getattr(inputs, 'media', None)
            if media is not None and hasattr(media, 'to'):
                media = media.to(self.device)
            
            output_ids = self.model.generate(
                input_ids=input_ids,
                media=media,
                media_config=getattr(inputs, 'media_config', None),
                generation_config=self.generation_config,
            )
            
            response = self.processor.tokenizer.batch_decode(
                output_ids, 
                skip_special_tokens=True
            )[0]
            
            return {"response": response, "success": True}
            
        except Exception as e:
            logger.error(f"Error in image inference: {e}")
            return {"error": str(e), "success": False}
    
    def infer_video(self, video_path: str, prompt: str) -> Dict[str, Any]:
        """Run inference on a video (with audio)"""
        try:
            if not self.is_loaded:
                return {"error": "Model not loaded"}
            
            conversation = [{
                "role": "user",
                "content": [
                    {"type": "video", "video": video_path},
                    {"type": "text", "text": prompt}
                ]
            }]
            
            text = self.processor.apply_chat_template(
                conversation, 
                tokenize=False, 
                add_generation_prompt=True
            )
            
            inputs = self.processor([text])
            
            # Move inputs to the same device as model
            input_ids = inputs.input_ids.to(self.device)
            media = getattr(inputs, 'media', None)
            if media is not None and hasattr(media, 'to'):
                media = media.to(self.device)
            
            output_ids = self.model.generate(
                input_ids=input_ids,
                media=media,
                media_config=getattr(inputs, 'media_config', None),
                generation_config=self.generation_config,
            )
            
            response = self.processor.tokenizer.batch_decode(
                output_ids, 
                skip_special_tokens=True
            )[0]
            
            return {"response": response, "success": True}
            
        except Exception as e:
            logger.error(f"Error in video inference: {e}")
            return {"error": str(e), "success": False}
    
    def infer_audio(self, audio_path: str, prompt: str) -> Dict[str, Any]:
        """Run inference on audio"""
        try:
            if not self.is_loaded:
                return {"error": "Model not loaded"}
            
            conversation = [{
                "role": "user",
                "content": [
                    {"type": "audio", "audio": audio_path},
                    {"type": "text", "text": prompt}
                ]
            }]
            
            text = self.processor.apply_chat_template(
                conversation, 
                tokenize=False, 
                add_generation_prompt=True
            )
            
            inputs = self.processor([text])
            
            # Move inputs to the same device as model
            input_ids = inputs.input_ids.to(self.device)
            media = getattr(inputs, 'media', None)
            if media is not None and hasattr(media, 'to'):
                media = media.to(self.device)
            
            output_ids = self.model.generate(
                input_ids=input_ids,
                media=media,
                media_config=getattr(inputs, 'media_config', None),
                generation_config=self.generation_config,
            )
            
            response = self.processor.tokenizer.batch_decode(
                output_ids, 
                skip_special_tokens=True
            )[0]
            
            return {"response": response, "success": True}
            
        except Exception as e:
            logger.error(f"Error in audio inference: {e}")
            return {"error": str(e), "success": False}
    
    def get_status(self) -> Dict[str, Any]:
        """Get model status information"""
        return {
            "is_loaded": self.is_loaded,
            "model_name": config.MODEL_NAME,
            "model_path": config.MODEL_PATH,
            "device": config.DEVICE,
            "num_video_frames": config.NUM_VIDEO_FRAMES,
            "audio_length": config.AUDIO_LENGTH,
        }


# Global model instance
model_instance = OmniVinciModel()

