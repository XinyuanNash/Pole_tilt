from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, BackgroundTasks
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageDraw
import io
import os
import shutil
import torch
import cv2
import numpy as np
import json
import time
import tempfile
import base64
from typing import List, Optional, Dict, Any
from datetime import datetime
import zipfile
import subprocess
import sys
import requests
import socket
import ssl
import logging

# 本目录(sam3API)要在 sys.path 里,才能 import 同目录的 inference_autocast。
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from inference_autocast import install_autocast  # noqa: E402

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Remove unused imports for video tracking services and utils

# 创建标准错误响应的辅助函数
def create_error_response(error_message: str, status_code: int = 500, error_code: str = None):
    """创建标准化的错误响应"""
    return JSONResponse({
        "success": False,
        "error": error_message,
        "error_code": error_code
    }, status_code=status_code)

# 添加numpy数组转换函数
def convert_numpy_to_native(obj):
    """将numpy对象转换为Python原生类型，用于JSON序列化"""
    import numpy as np
    
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.generic):
        return obj.item()
    elif isinstance(obj, dict):
        return {k: convert_numpy_to_native(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy_to_native(v) for v in obj]
    return obj

# Add SAM3 paths
sys.path.append('/sam3_xy/sam3_xy/sam3/facebook')
sys.path.append('/sam3_xy/sam3_xy/sam3')
translation_available = False
zh_en_translation_available = False
argostranslate_translate = None
argostranslate_package = None

# Lazy initialization function for translation
def init_translation():
    """
    Lazy initialization for translation libraries to avoid startup delays
    """
    global translation_available, zh_en_translation_available
    global argostranslate_translate, argostranslate_package
    
    if translation_available:
        return  # Already initialized
    
    try:
        import argostranslate.translate
        import argostranslate.package
        argostranslate_translate = argostranslate.translate
        argostranslate_package = argostranslate.package
        translation_available = True
        
        print("Argos Translate initialized successfully")
        
    except ImportError:
        print("Warning: Argos Translate not available. Translation functionality will be disabled.")
        translation_available = False
        return

# Translation helper functions
def detect_chinese(text):
    """
    Detect if text contains Chinese characters
    """
    if not text:
        return False
    for char in text:
        if '\u4e00' <= char <= '\u9fff':
            return True
    return False

def download_and_install_zh_en_model():
    """
    Download and install zh-en translation model using various methods
    """
    init_translation()  # Ensure translation is initialized
    
    if not translation_available:
        return False
    
    try:
        print("Attempting to install zh-en translation model using Python API...")
        # Update package index
        argostranslate_package.update_package_index()
        
        # Install zh-en translation package
        available_packages = argostranslate_package.get_available_packages()
        for package in available_packages:
            if package.from_code == "zh" and package.to_code == "en":
                # Try with timeout handling
                
                # Set timeout for HTTP requests
                socket.setdefaulttimeout(30)
                
                # Disable SSL verification if needed
                context = ssl._create_unverified_context()
                
                # Install the package
                argostranslate_package.install_from_path(package.download())
                print("Successfully installed zh-en translation model using Python API")
                return True
        
        print("zh-en package not found in available packages")
        return False
    except Exception as e:
        print(f"Failed to install zh-en model using Python API: {e}")
        
        # Try using command line with pip mirror
        try:
            print("Attempting to install zh-en translation model using pip mirror...")
            # Use Tsinghua mirror for faster download in China
            subprocess.run([
                "pip", "install", "-i", "https://pypi.tuna.tsinghua.edu.cn/simple",
                "argostranslate-files-zh-en"
            ], check=True, timeout=60)
            print("Successfully installed zh-en translation model using pip mirror")
            return True
        except Exception as cmd_e:
            print(f"Failed to install zh-en model using pip mirror: {cmd_e}")
            return False

def translate_chinese_to_english(text):
    """
    Translate Chinese text to English using Argos Translate
    """
    if not text:
        return text
    
    init_translation()  # Ensure translation is initialized
    
    if not translation_available:
        return text
    
    # Check if zh-en translation model is available locally first
    global zh_en_translation_available
    if not zh_en_translation_available:
        print("Checking for locally installed zh-en translation model...")
        try:
            # Check if translation model is already installed locally
            installed_languages = argostranslate_translate.get_installed_languages()
            zh_lang = None
            en_lang = None
            
            for lang in installed_languages:
                if lang.code == "zh":
                    zh_lang = lang
                if lang.code == "en":
                    en_lang = lang
            
            if zh_lang and en_lang:
                try:
                    translation = zh_lang.get_translation(en_lang)
                    zh_en_translation_available = True
                    print("Found locally installed zh-en translation model")
                except Exception as e:
                    print(f"Local zh-en model found but failed to load: {e}")
                    # Check if it's a Stanza resources error
                    if "Could not load Stanza resources" in str(e) or "stanza" in str(e).lower():
                        print("Attempting to download Stanza resources for local model...")
                        try:
                            import stanza
                            # Try to download Stanza resources
                            print("Downloading Stanza resources...")
                            stanza.download('zh', model_dir='./stanza_resources', processors='tokenize', verbose=True)
                            stanza.download('en', model_dir='./stanza_resources', processors='tokenize', verbose=True)
                            # Set the environment variable to use the downloaded resources
                            os.environ['STANZA_RESOURCES_DIR'] = './stanza_resources'
                            print("Successfully downloaded Stanza resources")
                            # Recheck translation availability
                            translation = zh_lang.get_translation(en_lang)
                            zh_en_translation_available = True
                        except Exception as stanza_e:
                            print(f"Failed to download Stanza resources: {stanza_e}")
                    else:
                        print("Other error with local model, skipping translation")
        except Exception as e:
            print(f"Error checking local translation model: {e}")
        
        # Only try to download if local model check failed
        if not zh_en_translation_available:
            print("No local zh-en translation model found, attempting to download...")
            if download_and_install_zh_en_model():
                print("Model downloaded and installed, checking availability...")
                try:
                    installed_languages = argostranslate_translate.get_installed_languages()
                    zh_lang = None
                    en_lang = None
                    
                    for lang in installed_languages:
                        if lang.code == "zh":
                            zh_lang = lang
                        if lang.code == "en":
                            en_lang = lang
                    
                    if zh_lang and en_lang:
                        translation = zh_lang.get_translation(en_lang)
                        zh_en_translation_available = True
                        print("Successfully loaded downloaded zh-en translation model")
                except Exception as e:
                    print(f"Failed to load downloaded model: {e}")
            else:
                print("Could not download zh-en model")
    
    try:
        if zh_en_translation_available:
            translated_text = argostranslate_translate.translate(text, "zh", "en")
            print(f"Translation successful: '{text}' -> '{translated_text}'")
            return translated_text
        else:
            print("Translation skipped: zh-en model not available")
            return text
    except Exception as e:
        print(f"Translation failed: {str(e)}")
        # Set zh_en_translation_available to False to avoid repeated failed attempts
        zh_en_translation_available = False
        return text

def process_prompt(prompt):
    """
    Process prompt: detect language and translate if Chinese
    """
    if not prompt:
        return prompt
    
    if detect_chinese(prompt):
        translated_prompt = translate_chinese_to_english(prompt)
        print(f"Translated prompt: '{prompt}' -> '{translated_prompt}'")
        return translated_prompt
    return prompt

# Prevent Stanza from automatically downloading models
import os
os.environ['STANZA_RESOURCES_DIR'] = '/dev/null'
os.environ['STANZA_DOWNLOAD_METHOD'] = 'none'

app = FastAPI(
    title="SAM3 Complete API",
    description="Complete SAM3 API with segmentation, mask generation, 3D model creation, and video tracking",
    version="2.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create output directory if it doesn't exist
import os
output_dir = "./output"
if not os.path.exists(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    print(f"✅ Created output directory: {output_dir}")

# Mount static directories
app.mount("/output", StaticFiles(directory=output_dir), name="output")

# Note: batch_output is in sam-3d-object container
# To access: use proxy endpoint or create shared volume

# Initialize SAM3 model with robust error handling
model_loaded = False
processor = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_error = None

# Multiple potential model paths to try
model_paths = [
    "/sam3_xy/sam3_xy/sam3/facebook/sam3/sam3.pt",
    "/sam3_xy/sam3_xy/sam3/facebook"

]

print(f"Initializing SAM3 API - Device: {device}")
print(f"CUDA available: {torch.cuda.is_available()}")

# Attempt to load SAM3 model
for checkpoint_path in model_paths:
    try:
        print(f"Trying to load model from: {checkpoint_path}")
        
        if not os.path.exists(checkpoint_path):
            print(f"Model path not found: {checkpoint_path}")
            continue
            
        # Try importing required modules
        try:
            from sam3.sam3.model_builder import build_sam3_image_model
            from sam3_processor_extended import Sam3ProcessorExtended as Sam3Processor
            from sam3.sam3.visualization_utils import plot_results
            print("Successfully imported SAM3 modules")
        except ImportError as e:
            print(f"Failed to import SAM3 modules: {e}")
            # Try alternative import paths
            try:
                from sam3.model_builder import build_sam3_image_model
                from sam3_processor_extended import Sam3ProcessorExtended as Sam3Processor
                from sam3.visualization_utils import plot_results
                print("Successfully imported SAM3 modules from alternative path")
            except ImportError as e2:
                print(f"Failed to import from alternative path: {e2}")
                continue
        
        # Load the model
        model = build_sam3_image_model(checkpoint_path=checkpoint_path)
        processor = Sam3Processor(model)
        # 每次推理显式套 bf16 autocast —— 详见 inference_autocast 的模块 docstring。
        # 不套的话,工作线程里 autocast 是关的,fc2 会撞 "mat1 BFloat16, mat2 Float"。
        install_autocast(processor)
        model.to(device)
        model_loaded = True
        model_error = None
        print(f"✅ SAM3 Model loaded successfully on {device} from {checkpoint_path}")
        break
        
    except Exception as e:
        model_error = str(e)
        print(f"❌ Failed to load model from {checkpoint_path}: {e}")
        continue

if not model_loaded:
    print(f"⚠️  SAM3 Model failed to load. Error: {model_error}")
    print("🔧 API will run in demo mode with basic functionality")

# Initialize SAM3 video predictor
video_predictor = None
video_predictor_loaded = False
video_predictor_error = None

# Try to load video predictor independently of image model
try:
    print("📹 Initializing SAM3 video predictor...")
    
    # Import required modules
    try:
        from sam3.model_builder import build_sam3_video_predictor
        print("✅ Successfully imported SAM3 video predictor modules")
    except ImportError as e:
        # Try alternative import paths
        try:
            sys.path.append('/sam3_xy/sam3_xy/sam3/facebook/sam3')
            from sam3.model_builder import build_sam3_video_predictor
            print("✅ Successfully imported SAM3 video predictor modules from alternative path")
        except ImportError as e2:
            raise ImportError(f"Failed to import SAM3 video predictor modules: {e2}")
    
    # Try to find a valid checkpoint path for video predictor
    valid_checkpoint_path = None
    print(f"🔍 Checking model paths: {model_paths}")
    for path in model_paths:
        if os.path.exists(path):
            valid_checkpoint_path = path
            print(f"✅ Found valid model path for video predictor: {valid_checkpoint_path}")
            break
    
    if valid_checkpoint_path:
        print(f"🚀 Building SAM3 video predictor with checkpoint: {valid_checkpoint_path}")
        print(f"📚 Using BPE path: /sam3_xy/sam3_xy/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz")
        
        video_predictor = build_sam3_video_predictor(
            checkpoint_path=valid_checkpoint_path,
            bpe_path='/sam3_xy/sam3_xy/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz',
            has_presence_token=True,
            apply_temporal_disambiguation=True,
            gpus_to_use=[0]
        )
        video_predictor_loaded = True
        print("🎉 SAM3 Video Predictor loaded successfully")
    else:
        video_predictor_error = "No valid model checkpoint found"
        print(f"❌ Failed to initialize SAM3 video predictor: {video_predictor_error}")
        print(f"📋 Checked paths: {model_paths}")
except ImportError as e:
    video_predictor_error = f"Import error: {str(e)}"
    print(f"❌ Failed to import SAM3 video predictor modules: {e}")
    print("💡 Suggestion: Please install missing dependencies, e.g., 'pip install iopath'")
    import traceback
    traceback.print_exc()
except Exception as e:
    video_predictor_error = str(e)
    print(f"❌ Failed to initialize SAM3 video predictor: {e}")
    print("🔧 Attempting to diagnose the issue...")
    import traceback
    traceback.print_exc()
    
if video_predictor_loaded:
    print("✅ Video tracking functionality enabled")
else:
    print("🔧 Video functionality will be disabled")
    print(f"📝 Error details: {video_predictor_error}")

# ============= Utility Functions =============

def reconstruct_video_from_interval(video_content, frame_interval, output_path):
    """
    根据指定间隔从原始视频中提取帧并重新组合成视频
    
    Args:
        video_content: 原始视频内容（bytes）
        frame_interval: 帧提取间隔
        output_path: 重构后的视频输出路径
        
    Returns:
        重构后的视频元数据（帧率、分辨率、总帧数等）
    """
    import cv2
    import numpy as np
    import tempfile
    import os
    
    # Create temporary video file
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp_video_file:
        tmp_video_file.write(video_content)
        tmp_video_path = tmp_video_file.name
    
    try:
        # Open video file
        cap = cv2.VideoCapture(tmp_video_path)
        if not cap.isOpened():
            raise Exception("Failed to open video file")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0 if cap.get(cv2.CAP_PROP_POS_MSEC) > 0 else 0.0
        
        # Calculate duration if not available
        if duration == 0.0 and fps > 0 and total_frames > 0:
            duration = total_frames / fps
        
        print(f"📹 Original Video Info: {total_frames} frames, {fps:.2f} FPS, {width}x{height}, {duration:.2f}s")
        print(f"🔄 Reconstructing video with frame interval: {frame_interval}")
        
        # Define codec and create VideoWriter object
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Extract frames at specified interval and write to output video
        frame_idx = 0
        reconstructed_frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % frame_interval == 0:
                out.write(frame)
                reconstructed_frame_count += 1
            
            frame_idx += 1
        
        # Release resources
        cap.release()
        out.release()
        
        print(f"✅ Reconstructed video with {reconstructed_frame_count} frames")
        print(f"📁 Output video saved to: {output_path}")
        
        # Return video metadata
        return {
            "fps": fps,
            "total_frames": total_frames,
            "reconstructed_frames": reconstructed_frame_count,
            "width": width,
            "height": height,
            "duration": duration
        }
    
    finally:
        # Clean up temporary video file
        if os.path.exists(tmp_video_path):
            os.remove(tmp_video_path)


async def process_video_with_tracking(video_content, prompt, frame_interval, output_dir, original_names=None, original_filename=None):
    """
    Process video using SAM3 video tracker with text prompt

    Args:
        video_content: Video file content as bytes
        prompt: Text prompt for segmentation
        frame_interval: Frame interval for processing
        output_dir: Output directory for results
        original_names: List of original image names (for mask naming)

    Returns:
        JSONResponse data if successful, None if failed
    """
    from PIL import Image

    try:
        print(f"📹 Starting video tracking process with prompt: '{prompt}'")
        print(f"📁 Output directory: {output_dir}")

        # Save uploaded video to temp file (preserve original extension for TS / webm etc.)
        print(f"💾 Saving video to temporary file...")
        temp_video_path = save_video_to_temp_file(video_content, original_filename)
        print(f"✅ Video saved to: {temp_video_path}")

        # Reconstruct video with specified frame interval
        print(f"🔄 Reconstructing video with frame interval: {frame_interval}...")
        base, _ext = os.path.splitext(temp_video_path)
        reconstructed_video_path = f"{base}_reconstructed{_ext}"
        video_metadata = reconstruct_video_from_interval(video_content, frame_interval, reconstructed_video_path)

        total_frames = video_metadata["total_frames"]
        fps = video_metadata["fps"]
        width = video_metadata["width"]
        height = video_metadata["height"]
        duration = video_metadata["duration"]
        reconstructed_frames = video_metadata["reconstructed_frames"]

        print(f"📹 Video info: {fps:.2f} FPS, {width}x{height}, {duration:.2f}s")

        # Extract video frames for visualization (only for result processing)
        print(f"🎬 Extracting frames from original video for visualization...")
        extracted_frames, _, _, _, _, _ = extract_frames_from_video(video_content, frame_interval, output_dir)

        if not extracted_frames:
            print(f"❌ No frames extracted from video")
            cleanup_temp_file(temp_video_path)
            cleanup_temp_file(reconstructed_video_path)
            return None

        print(f"✅ Reconstructed {reconstructed_frames} frames from {total_frames} total frames")
        print(f"Extracted {len(extracted_frames)} frames for processing")

        # Start video session using reconstructed video
        print(f"🚀 Starting video tracking session with reconstructed video...")
        session_response = video_predictor.handle_request(
            request=dict(
                type="start_session",
                resource_path=reconstructed_video_path,
                frame_interval=1  # Use 1 since we've already reconstructed the video
            )
        )

        session_id = session_response["session_id"]
        print(f"Video session started with ID: {session_id}")

        # Add text prompt using SAM3 text tracking
        print(f"Adding text prompt: '{prompt}'")

        prompt_response = video_predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=0,
                text=prompt,
                obj_id=0
            )
        )

        print(f"Text prompt added successfully")

        # Workaround: Manually update previous_stages_out since add_prompt doesn't do it
        session = video_predictor._all_inference_states.get(session_id)
        if session:
            inference_state = session["state"]
            previous_stages_out = inference_state.get("previous_stages_out", [])
            if len(previous_stages_out) > 0 and previous_stages_out[0] is None:
                inference_state["previous_stages_out"][0] = "_THIS_FRAME_HAS_OUTPUTS_"
                print(f"Workaround: Manually set previous_stages_out[0] = '_THIS_FRAME_HAS_OUTPUTS_'")

        # Step 3: Propagate tracking results through the video
        # Only forward propagation to avoid duplicate frames
        propagation_responses = []
        print(f"Propagating tracking results (forward only)...")

        stream_request = dict(
            type="propagate_in_video",
            session_id=session_id,
            propagation_direction="forward"
        )

        for response in video_predictor.handle_stream_request(stream_request):
            serializable_response = convert_numpy_to_native(response)
            propagation_responses.append(serializable_response)

            # Log progress every 10 frames
            if len(propagation_responses) % 10 == 0:
                print(f"Processed {len(propagation_responses)} frames...")

        print(f"Tracking propagation completed for {len(propagation_responses)} frames")

        # Close session
        print(f"🔒 Closing video session...")
        video_predictor.handle_request(
            request=dict(
                type="close_session",
                session_id=session_id
            )
        )
        print(f"✅ Video session closed")

        # Cleanup temp files
        cleanup_temp_file(temp_video_path)
        cleanup_temp_file(reconstructed_video_path)

        # Process tracking results
        all_results = []
        frame_results = []

        print(f"📝 Processing tracking results for {len(propagation_responses)} frames...")

        # Create a mapping from frame index to extracted frame path
        frame_index_to_path = {}
        for extracted_idx, frame_path in enumerate(extracted_frames):
            # Add reconstructed video frame index (consecutive from 0)
            frame_index_to_path[extracted_idx] = frame_path
            # Also add original video frame index considering frame_interval
            original_frame_idx = extracted_idx * frame_interval
            frame_index_to_path[original_frame_idx] = frame_path

        for frame_response in propagation_responses:
            frame_idx = frame_response["frame_index"]
            outputs = frame_response["outputs"]

            print(f"🔍 Processing frame {frame_idx}...")

            # Get corresponding extracted frame path
            frame_path = frame_index_to_path.get(frame_idx)
            if not frame_path:
                # Try to find the closest frame path
                closest_idx = round(frame_idx / frame_interval) * frame_interval
                frame_path = frame_index_to_path.get(closest_idx)

            if not frame_path:
                print(f"⚠️  No extracted frame found for frame {frame_idx}, skipping...")
                continue

            print(f"📄 Using extracted frame: {frame_path}")

            # Create original_names_map if original_names provided
            if original_names and frame_idx < len(original_names):
                original_name = original_names[frame_idx]
            else:
                original_name = f"frame_{frame_idx:04d}"

            # Load frame for mask visualization
            try:
                img = Image.open(frame_path)
            except Exception as e:
                print(f"⚠️  Failed to load frame {frame_path}: {e}")
                continue

            frame_output = {
                "frame_idx": frame_idx,
                "frame_path": frame_path,
                "mask_count": 0,
                "masks": []
            }

            if outputs:
                print(f"🎭 Found outputs for frame {frame_idx}")

                # Check for different output formats
                if "out_binary_masks" in outputs:
                    masks = outputs["out_binary_masks"]
                    scores = outputs["out_obj_scores"] if "out_obj_scores" in outputs else [1.0] * len(masks)
                    boxes = outputs["out_boxes"] if "out_boxes" in outputs else [None] * len(masks)

                    frame_output["mask_count"] = len(masks)
                    print(f"🎭 Found {len(masks)} masks for frame {frame_idx}")

                    # Create mask directory
                    mask_dir = os.path.join(output_dir, "mask")
                    os.makedirs(mask_dir, exist_ok=True)

                    # Process each mask in the frame, only keep mask_0
                    for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
                        # Only save mask_0 to prevent naming conflicts
                        if i == 0:
                            # Save transparent mask with original image name
                            mask_filename = f"{original_name}.png"
                            mask_path = os.path.join(mask_dir, mask_filename)

                            try:
                                # Convert mask to numpy array if needed
                                if isinstance(mask, list):
                                    mask_np = np.array(mask)
                                else:
                                    mask_np = mask

                                # Create and save transparent mask
                                save_mask_with_background(img, mask_np, mask_path)

                                mask_result = {
                                    "mask_id": i,
                                    "score": float(score),
                                    "box": [float(x) for x in box] if box is not None else None,
                                    "track_id": i,
                                    "transparent_mask_url": f"/output/{os.path.basename(output_dir)}/mask/{mask_filename}"
                                }

                                frame_output["masks"].append(mask_result)
                                all_results.append(mask_result)
                                print(f"✅ Saved mask {i} for frame {frame_idx}: {mask_path}")
                            except Exception as e:
                                print(f"⚠️  Failed to process mask {i} for frame {frame_idx}: {e}")
                                import traceback
                                traceback.print_exc()
                                continue

            frame_results.append(frame_output)

        print(f"✅ Processing completed for all frames")
        print(f"📊 Total masks generated: {len(all_results)}")
        print(f"📊 Processed frames with masks: {len([r for r in frame_results if r['mask_count'] > 0])}")

        # Generate summary of tracking results
        tracking_summary = {
            "total_frames_tracked": len(propagation_responses),
            "frames_with_masks": len([r for r in frame_results if r['mask_count'] > 0]),
            "total_masks": len(all_results),
            "average_masks_per_frame": len(all_results) / len(propagation_responses) if propagation_responses else 0
        }

        print(f"📋 Tracking summary: {tracking_summary}")

        # 清理临时文件
        cleanup_temp_frames(output_dir)

        return {
            "success": True,
            "prompt": prompt,
            "is_video": True,
            "video_info": {
                "original_filename": "video.mp4",
                "frame_interval": frame_interval,
                "total_frames": total_frames,
                "processed_frames": len([r for r in frame_results if r["mask_count"] > 0]),
                "extracted_frames": len(extracted_frames),
                "fps": fps,
                "resolution": f"{width}x{height}",
                "duration": duration
            },
            "total_masks": len(all_results),
            "frame_results": frame_results,
            "results": all_results,
            "output_dir": f"/output/{os.path.basename(output_dir)}",
            "tracking_info": {
                "session_id": session_id,
                "has_tracking": True,
                "total_frames_processed": len(propagation_responses),
                "summary": tracking_summary
            }
        }
    except Exception as e:
        error_msg = str(e)
        print(f"❌ Video tracker failed with text prompt: {error_msg}")
        import traceback
        traceback.print_exc()
        # 发生异常时也清理临时文件
        cleanup_temp_frames(output_dir)
        return None


def images_to_video(image_paths, output_video_path, fps=30):
    """
    Convert a list of images to a video file using OpenCV

    Args:
        image_paths: List of paths to image files (will be processed in order)
        output_video_path: Path to output video file
        fps: Frames per second for the output video

    Returns:
        Path to the created video file
    """
    import cv2
    import numpy as np
    from PIL import Image

    if not image_paths:
        raise ValueError("No image paths provided")

    # Load first image to get dimensions
    first_img = Image.open(image_paths[0])
    width, height = first_img.size
    print(f"📹 Creating video from {len(image_paths)} images at {width}x{height}")

    # Initialize VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    if not out.isOpened():
        raise Exception(f"Failed to create video writer for {output_video_path}")

    try:
        for idx, img_path in enumerate(image_paths):
            img = Image.open(img_path)
            # Convert to RGB (in case of RGBA or grayscale)
            img = img.convert('RGB')
            # Resize if needed
            if img.size != (width, height):
                img = img.resize((width, height), Image.LANCZOS)
            # Convert to numpy array (BGR for OpenCV)
            frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            out.write(frame)

            if (idx + 1) % 10 == 0:
                print(f"  Processed {idx + 1}/{len(image_paths)} frames")
    finally:
        out.release()

    print(f"✅ Video created: {output_video_path}")
    return output_video_path


async def process_video_with_boxes_tracking(video_content, boxes, frame_interval, output_dir, original_filename=None):
    """
    Process video using SAM3 video tracker with box prompts
    
    Args:
        video_content: Video file content as bytes
        boxes: List of boxes for segmentation
        frame_interval: Frame interval for processing
        output_dir: Output directory for results
        
    Returns:
        JSONResponse data if successful, None if failed
    """
    try:
        print(f"📹 Starting video tracking with boxes")
        print(f"📁 Output directory: {output_dir}")
        
        # Save uploaded video to temp file
        print(f"💾 Saving video to temporary file...")
        temp_video_path = save_video_to_temp_file(video_content)
        print(f"✅ Video saved to: {temp_video_path}")
        
        # Reconstruct video with specified frame interval
        print(f"🔄 Reconstructing video with frame interval: {frame_interval}...")
        reconstructed_video_path = temp_video_path.replace('.mp4', '_reconstructed.mp4')
        video_metadata = reconstruct_video_from_interval(video_content, frame_interval, reconstructed_video_path)
        
        total_frames = video_metadata["total_frames"]
        fps = video_metadata["fps"]
        width = video_metadata["width"]
        height = video_metadata["height"]
        duration = video_metadata["duration"]
        reconstructed_frames = video_metadata["reconstructed_frames"]
        
        print(f"📹 Video info: {fps:.2f} FPS, {width}x{height}, {duration:.2f}s")
        print(f"✅ Reconstructed {reconstructed_frames} frames from {total_frames} total frames")
        
        # Extract video frames for visualization (only for result processing)
        print(f"🎬 Extracting frames from original video for visualization...")
        extracted_frames, _, _, _, _, _ = extract_frames_from_video(video_content, frame_interval, output_dir)
        
        if not extracted_frames:
            print(f"❌ No frames extracted from video")
            cleanup_temp_file(temp_video_path)
            cleanup_temp_file(reconstructed_video_path)
            return None
        
        # Start video session using reconstructed video
        print(f"🚀 Starting video tracking session with reconstructed video...")
        session_response = video_predictor.handle_request(
            request=dict(
                type="start_session",
                resource_path=reconstructed_video_path,
                frame_interval=1  # Use 1 since we've already reconstructed the video
            )
        )
        
        session_id = session_response["session_id"]
        print(f"✅ Video session started with ID: {session_id}")

        # Step 2: Add box prompt directly
        # Convert boxes from [x1, y1, x2, y2] relative format to [xmin, ymin, width, height] normalized format
        normalized_boxes = []
        box_labels = []
        
        for i, box in enumerate(boxes):
            print(f"📋 Box {i} input: {box}")
            
            # Check if box is in [x1, y1, x2, y2] format (relative coordinates)
            if len(box) == 4:
                x1, y1, x2, y2 = box
                
                # Validate input box coordinates are in [0, 1] range
                if not (0 <= x1 <= 1 and 0 <= y1 <= 1 and 0 <= x2 <= 1 and 0 <= y2 <= 1):
                    print(f"⚠️  Box {i} coordinates out of range, skipping...")
                    continue
                
                # Ensure x1 < x2 and y1 < y2
                xmin = min(x1, x2)
                ymin = min(y1, y2)
                xmax = max(x1, x2)
                ymax = max(y1, y2)
                
                # Calculate width and height
                width = xmax - xmin
                height = ymax - ymin
                
                # Validate the box has actual area
                if width <= 0 or height <= 0:
                    print(f"⚠️  Box {i} has zero area, skipping...")
                    continue
                
                # Ensure all coordinates are within [0, 1] range (should already be true, but just in case)
                xmin = max(0.0, xmin)
                ymin = max(0.0, ymin)
                width = min(1.0 - xmin, width)
                height = min(1.0 - ymin, height)
                
                normalized_box = [xmin, ymin, width, height]
                normalized_boxes.append(normalized_box)
                box_labels.append(1)  # 1 for foreground
                
                # Log the conversion for debugging
                print(f"📋 Box {i} conversion:")
                print(f"   Input: [x1={x1}, y1={y1}, x2={x2}, y2={y2}]")
                print(f"   Output: [xmin={xmin}, ymin={ymin}, width={width}, height={height}]")
            else:
                print(f"⚠️  Invalid box {i} format, skipping...")
                continue
        
        if not normalized_boxes:
            print(f"❌ No valid boxes after processing, skipping box prompt...")
            return None
        
        prompt_response = video_predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=0,
                bounding_boxes=normalized_boxes,
                bounding_box_labels=box_labels,
                obj_id=0  # 添加obj_id参数，与点分割保持一致
            )
        )
        
        print(f"Box prompt added successfully")

        # Step 3: Propagate tracking results (forward only to avoid duplicates)
        propagation_responses = []
        print(f"Propagating tracking results with box refinement (forward only)...")

        stream_request = dict(
            type="propagate_in_video",
            session_id=session_id,
            propagation_direction="forward"
        )
        
        for response in video_predictor.handle_stream_request(stream_request):
            serializable_response = convert_numpy_to_native(response)
            propagation_responses.append(serializable_response)
            
            # Log progress every 10 frames
            if len(propagation_responses) % 10 == 0:
                print(f"🔄 Processed {len(propagation_responses)} frames...")
        
        print(f"✅ Tracking propagation completed for {len(propagation_responses)} frames")
        
        # Close session
        print(f"🔒 Closing video session...")
        video_predictor.handle_request(
            request=dict(
                type="close_session",
                session_id=session_id
            )
        )
        print(f"✅ Video session closed")
        
        # Cleanup temp files
        cleanup_temp_file(temp_video_path)
        cleanup_temp_file(reconstructed_video_path)
        
        # Process tracking results
        all_results = []
        frame_results = []
        
        print(f"📝 Processing tracking results for {len(propagation_responses)} frames...")
        
        # Create a mapping from frame index to extracted frame path
        frame_index_to_path = {}
        for extracted_idx, frame_path in enumerate(extracted_frames):
            # 重构后的视频帧索引是连续的，使用extracted_idx作为frame_idx
            # 但同时支持实际帧索引查询，添加实际帧索引到extracted_idx的映射
            frame_index_to_path[extracted_idx] = frame_path
            # 同时添加实际帧索引的映射，考虑frame_interval
            actual_frame_idx = extracted_idx * frame_interval
            frame_index_to_path[actual_frame_idx] = frame_path
        
        for frame_response in propagation_responses:
            frame_idx = frame_response["frame_index"]
            outputs = frame_response["outputs"]
            
            print(f"🔍 Processing frame {frame_idx}...")
            
            # Get corresponding extracted frame path
            frame_path = frame_index_to_path.get(frame_idx)
            if not frame_path:
                closest_idx = round(frame_idx / frame_interval) * frame_interval
                frame_path = frame_index_to_path.get(closest_idx)
                
            if not frame_path:
                print(f"⚠️  No extracted frame found for frame {frame_idx}, skipping...")
                continue
            
            print(f"📄 Using extracted frame: {frame_path}")
            
            # Load frame for mask visualization
            try:
                img = Image.open(frame_path)
            except Exception as e:
                print(f"⚠️  Failed to load frame {frame_path}: {e}")
                continue
            
            frame_output = {
                "frame_idx": frame_idx,
                "frame_path": frame_path,
                "mask_count": 0,
                "masks": []
            }
            
            if outputs and "out_binary_masks" in outputs:
                masks = outputs["out_binary_masks"]
                scores = outputs["out_obj_scores"] if "out_obj_scores" in outputs else [1.0] * len(masks)
                boxes = outputs["out_boxes"] if "out_boxes" in outputs else [None] * len(masks)
                
                frame_output["mask_count"] = len(masks)
                print(f"🎭 Found {len(masks)} masks for frame {frame_idx}")
                
                # Create mask directory
                mask_dir = os.path.join(output_dir, "mask")
                os.makedirs(mask_dir, exist_ok=True)
                
                # Process each mask in the frame, only keep mask_0
                for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
                    # Only save mask_0 to prevent naming conflicts
                    if i == 0:
                        # Save transparent mask with same name as original frame
                        mask_filename = f"{original_name}.png"
                        mask_path = os.path.join(mask_dir, mask_filename)
                        
                        try:
                            # Convert mask to numpy array if needed
                            if isinstance(mask, list):
                                mask_np = np.array(mask)
                            else:
                                mask_np = mask
                            
                            # Create and save transparent mask
                            save_mask_with_background(img, mask_np, mask_path)
                            
                            mask_result = {
                                "mask_id": i,
                                "score": float(score),
                                "box": [float(x) for x in box] if box is not None else None,
                                "track_id": i,  # Add track ID for tracking information
                                "transparent_mask_url": f"/output/{os.path.basename(output_dir)}/mask/{mask_filename}"
                            }
                            
                            frame_output["masks"].append(mask_result)
                            all_results.append(mask_result)
                            print(f"✅ Saved mask {i} for frame {frame_idx}: {mask_path}")
                        except Exception as e:
                            print(f"⚠️  Failed to process mask {i} for frame {frame_idx}: {e}")
                            import traceback
                            traceback.print_exc()
                            continue
            
            frame_results.append(frame_output)
        
        print(f"✅ Processing completed for all frames")
        print(f"📊 Total masks generated: {len(all_results)}")
        print(f"📊 Processed frames with masks: {len([r for r in frame_results if r['mask_count'] > 0])}")
        
        # Generate summary of tracking results
        tracking_summary = {
            "total_frames_tracked": len(propagation_responses),
            "frames_with_masks": len([r for r in frame_results if r['mask_count'] > 0]),
            "total_masks": len(all_results),
            "average_masks_per_frame": len(all_results) / len(propagation_responses) if propagation_responses else 0
        }
        
        print(f"📋 Tracking summary: {tracking_summary}")

        # 清理临时文件
        cleanup_temp_frames(output_dir)

        return {
            "success": True,
            "boxes": boxes,
            "is_video": True,
            "video_info": {
                "original_filename": "video.mp4",  # This will be updated by the caller
                "frame_interval": frame_interval,
                "total_frames": total_frames,
                "processed_frames": len([r for r in frame_results if r["mask_count"] > 0]),
                "extracted_frames": len(extracted_frames),
                "fps": fps,
                "resolution": f"{width}x{height}",
                "duration": duration
            },
            "total_masks": len(all_results),
            "frame_results": frame_results,
            "results": all_results,
            "output_dir": f"/output/{os.path.basename(output_dir)}",
            "tracking_info": {
                "session_id": session_id,
                "has_tracking": True,
                "total_frames_processed": len(propagation_responses),
                "summary": tracking_summary
            }
        }
    except Exception as e:
        print(f"❌ Video tracker failed with boxes: {str(e)}")
        import traceback
        traceback.print_exc()
        # 发生异常时也清理临时文件
        cleanup_temp_frames(output_dir)
        return None

async def process_video_with_points_tracking(video_content, points, is_positive, frame_interval, output_dir, original_names=None, original_filename=None):
    """
    Process video using SAM3 video tracker with point prompts

    Args:
        video_content: Video file content as bytes
        points: List of points for segmentation
        is_positive: List of point labels (1 for positive, 0 for negative)
        frame_interval: Frame interval for processing
        output_dir: Output directory for results
        original_names: List of original image names (for mask naming)

    Returns:
        JSONResponse data if successful, None if failed
    """
    import numpy as np
    from PIL import Image

    try:
        print(f"📹 Starting video tracking with points")
        print(f"📁 Output directory: {output_dir}")

        # Save uploaded video to temp file (preserve original extension for TS / webm etc.)
        print(f"💾 Saving video to temporary file...")
        temp_video_path = save_video_to_temp_file(video_content, original_filename)
        print(f"✅ Video saved to: {temp_video_path}")

        # Reconstruct video with specified frame interval
        print(f"🔄 Reconstructing video with frame interval: {frame_interval}...")
        base, _ext = os.path.splitext(temp_video_path)
        reconstructed_video_path = f"{base}_reconstructed{_ext}"
        video_metadata = reconstruct_video_from_interval(video_content, frame_interval, reconstructed_video_path)

        total_frames = video_metadata["total_frames"]
        fps = video_metadata["fps"]
        width = video_metadata["width"]
        height = video_metadata["height"]
        duration = video_metadata["duration"]
        reconstructed_frames = video_metadata["reconstructed_frames"]

        print(f"📹 Video info: {fps:.2f} FPS, {width}x{height}, {duration:.2f}s")

        # Extract video frames for visualization (only for result processing)
        # Note: extract_frames_from_video saves frames to output_dir with naming frame_XXXX.png
        print(f"🎬 Extracting frames from original video for visualization...")
        extracted_frames, _, _, _, _, _ = extract_frames_from_video(video_content, frame_interval, output_dir)
        if not extracted_frames:
            print(f"No frames extracted from video")
            cleanup_temp_file(temp_video_path)
            cleanup_temp_file(reconstructed_video_path)
            return None

        print(f"Reconstructed {reconstructed_frames} frames from {total_frames} total frames")
        print(f"Extracted {len(extracted_frames)} frames for processing")

        # Start video session using reconstructed video
        print(f"🚀 Starting video tracking session with reconstructed video...")
        session_response = video_predictor.handle_request(
            request=dict(
                type="start_session",
                resource_path=reconstructed_video_path,
                frame_interval=1  # Use 1 since we've already reconstructed the video
            )
        )
        
        session_id = session_response["session_id"]
        print(f"Video session started with ID: {session_id}")

        # Step 2: Add point prompt directly (按照官方sam3example.py流程)
        print(f"Adding point prompt: {points.shape} with labels: {is_positive.shape}")
        print(f"Points data: {points[:3]}...")  # Debug: show first 3 points
        print(f"Labels data: {is_positive[:3]}...")  # Debug: show first 3 labels

        prompt_response = video_predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=0,
                points=points,
                point_labels=is_positive,
                obj_id=0
            )
        )

        print(f"Point prompt response keys: {prompt_response.keys() if isinstance(prompt_response, dict) else type(prompt_response)}")
        if isinstance(prompt_response, dict):
            print(f"Point prompt response frame_index: {prompt_response.get('frame_index')}")
            outputs = prompt_response.get('outputs', {})
            print(f"Point prompt outputs keys: {outputs.keys() if isinstance(outputs, dict) else type(outputs)}")
            if isinstance(outputs, dict):
                print(f"Number of masks: {len(outputs.get('out_binary_masks', []))}")
                print(f"Object IDs: {outputs.get('out_obj_ids', [])}")

        # Verify that add_prompt succeeded by checking action_history
        session = video_predictor._all_inference_states.get(session_id)
        if session:
            action_history = session["state"].get("action_history", [])
            print(f"Action history after add_prompt: {[a.get('type') for a in action_history]}")
            previous_stages_out = session["state"].get("previous_stages_out", [])
            non_none_frames = [i for i, out in enumerate(previous_stages_out) if out is not None]
            print(f"Frames with outputs: {non_none_frames}")

        print(f"Point prompt added successfully")

        # Workaround: Manually update previous_stages_out since add_prompt doesn't do it
        # This is a known issue in SAM3 where add_tracker_new_points doesn't update previous_stages_out
        session = video_predictor._all_inference_states.get(session_id)
        if session:
            inference_state = session["state"]
            previous_stages_out = inference_state.get("previous_stages_out", [])
            if len(previous_stages_out) > 0 and previous_stages_out[0] is None:
                inference_state["previous_stages_out"][0] = "_THIS_FRAME_HAS_OUTPUTS_"
                print(f"Workaround: Manually set previous_stages_out[0] = '_THIS_FRAME_HAS_OUTPUTS_'")
                print(f"Frames with outputs after workaround: {[i for i, out in enumerate(previous_stages_out) if out is not None]}")

        # Step 3: Propagate tracking results through the video
        # Only forward propagation to avoid duplicate frames
        propagation_responses = []
        print(f"Propagating tracking results (forward only)...")

        stream_request = dict(
            type="propagate_in_video",
            session_id=session_id,
            propagation_direction="forward"
        )

        for response in video_predictor.handle_stream_request(stream_request):
            serializable_response = convert_numpy_to_native(response)
            propagation_responses.append(serializable_response)

            # Log progress every 10 frames
            if len(propagation_responses) % 10 == 0:
                print(f"Processed {len(propagation_responses)} frames...")

        print(f"Tracking propagation completed for {len(propagation_responses)} frames")
        
        # Close session
        print(f"🔒 Closing video session...")
        video_predictor.handle_request(
            request=dict(
                type="close_session",
                session_id=session_id
            )
        )
        print(f"✅ Video session closed")
        
        # Cleanup temp files
        cleanup_temp_file(temp_video_path)
        cleanup_temp_file(reconstructed_video_path)
        
        # Process tracking results
        all_results = []
        frame_results = []

        print(f"📝 Processing tracking results for {len(propagation_responses)} frames...")

        # Create a mapping from frame index to extracted frame path
        # Both for reconstructed video frame index and original video frame index
        frame_index_to_path = {}
        for extracted_idx, frame_path in enumerate(extracted_frames):
            # Add reconstructed video frame index (consecutive from 0)
            frame_index_to_path[extracted_idx] = frame_path
            # Also add original video frame index considering frame_interval
            original_frame_idx = extracted_idx * frame_interval
            frame_index_to_path[original_frame_idx] = frame_path

        for frame_response in propagation_responses:
            frame_idx = frame_response["frame_index"]
            outputs = frame_response["outputs"]

            print(f"🔍 Processing frame {frame_idx}...")

            # Get corresponding extracted frame path
            frame_path = frame_index_to_path.get(frame_idx)
            if not frame_path:
                closest_idx = round(frame_idx / frame_interval) * frame_interval
                frame_path = frame_index_to_path.get(closest_idx)

            if not frame_path:
                print(f"⚠️  No extracted frame found for frame {frame_idx}, skipping...")
                continue

            print(f"📄 Using extracted frame: {frame_path}")

            # Create original_names_map if original_names provided
            # Map frame_idx to original image name
            if original_names and frame_idx < len(original_names):
                original_name = original_names[frame_idx]
            else:
                original_name = f"frame_{frame_idx:04d}"

            # Load frame for mask visualization
            try:
                img = Image.open(frame_path)
            except Exception as e:
                print(f"⚠️  Failed to load frame {frame_path}: {e}")
                continue

            frame_output = {
                "frame_idx": frame_idx,
                "frame_path": frame_path,
                "mask_count": 0,
                "masks": []
            }
            
            if outputs and "out_binary_masks" in outputs:
                masks = outputs["out_binary_masks"]
                scores = outputs["out_obj_scores"] if "out_obj_scores" in outputs else [1.0] * len(masks)
                boxes = outputs["out_boxes"] if "out_boxes" in outputs else [None] * len(masks)
                
                frame_output["mask_count"] = len(masks)
                print(f"🎭 Found {len(masks)} masks for frame {frame_idx}")
                
                # Create mask directory
                mask_dir = os.path.join(output_dir, "mask")
                os.makedirs(mask_dir, exist_ok=True)
                
                # Process each mask in the frame, only keep mask_0
                for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
                    # Only save mask_0 to prevent naming conflicts
                    if i == 0:
                        # Save transparent mask with same name as original frame
                        mask_filename = f"{original_name}.png"
                        mask_path = os.path.join(mask_dir, mask_filename)
                        
                        try:
                            # Convert mask to numpy array if needed
                            if isinstance(mask, list):
                                mask_np = np.array(mask)
                            else:
                                mask_np = mask
                            
                            # Create and save transparent mask
                            save_mask_with_background(img, mask_np, mask_path)
                            
                            mask_result = {
                                "mask_id": i,
                                "score": float(score),
                                "box": [float(x) for x in box] if box is not None else None,
                                "track_id": i,  # Add track ID for tracking information
                                "transparent_mask_url": f"/output/{os.path.basename(output_dir)}/mask/{mask_filename}"
                            }
                            
                            frame_output["masks"].append(mask_result)
                            all_results.append(mask_result)
                            print(f"✅ Saved mask {i} for frame {frame_idx}: {mask_path}")
                        except Exception as e:
                            print(f"⚠️  Failed to process mask {i} for frame {frame_idx}: {e}")
                            import traceback
                            traceback.print_exc()
                            continue
            
            frame_results.append(frame_output)
        
        print(f"✅ Processing completed for all frames")
        print(f"📊 Total masks generated: {len(all_results)}")
        print(f"📊 Processed frames with masks: {len([r for r in frame_results if r['mask_count'] > 0])}")
        
        # Generate summary of tracking results
        tracking_summary = {
            "total_frames_tracked": len(propagation_responses),
            "frames_with_masks": len([r for r in frame_results if r['mask_count'] > 0]),
            "total_masks": len(all_results),
            "average_masks_per_frame": len(all_results) / len(propagation_responses) if propagation_responses else 0
        }
        
        print(f"📋 Tracking summary: {tracking_summary}")

        # 清理临时文件
        cleanup_temp_frames(output_dir)

        return {
            "success": True,
            "points": points,
            "is_positive": is_positive,
            "is_video": True,
            "video_info": {
                "original_filename": "video.mp4",  # This will be updated by the caller
                "frame_interval": frame_interval,
                "total_frames": total_frames,
                "processed_frames": len([r for r in frame_results if r["mask_count"] > 0]),
                "extracted_frames": len(extracted_frames),
                "fps": fps,
                "resolution": f"{width}x{height}",
                "duration": duration
            },
            "total_masks": len(all_results),
            "frame_results": frame_results,
            "results": all_results,
            "output_dir": f"/output/{os.path.basename(output_dir)}",
            "tracking_info": {
                "session_id": session_id,
                "has_tracking": True,
                "total_frames_processed": len(propagation_responses),
                "summary": tracking_summary
            }
        }
    except Exception as e:
        error_msg = str(e)
        print(f"Video tracker failed with points: {error_msg}")
        import traceback
        traceback.print_exc()

        # Check for Triton CUDA kernel error (image resolution too large)
        if "Triton Error [CUDA]: invalid argument" in error_msg or "connected_components_triton" in error_msg:
            print("ERROR: Image resolution too large for SAM3 model.")
            print("The SAM3 model's Triton CUDA kernel has limitations with high-resolution images.")
            print("Possible solutions:")
            print("1. Resize images to smaller resolution before processing")
            print("2. Use a lower resolution video for tracking")

        # 发生异常时也清理临时文件
        cleanup_temp_frames(output_dir)
        return None


def extract_frames_from_video(video_content, frame_interval=1, output_dir=None, original_filename=None):
    """
    Extract frames from video with custom frame interval

    Args:
        video_content: Video file content as bytes
        frame_interval: Interval between frames to extract (in frames)
        output_dir: Directory to save extracted frames
        original_filename: Optional original filename; extension is preserved for cv2

    Returns:
        Tuple: (List of paths to extracted frames, total_frames, fps, width, height, duration)
    """
    import cv2
    import numpy as np
    import tempfile
    import os

    # Preserve original extension so cv2 picks the right decoder (e.g. .ts vs .mp4)
    suffix = '.mp4'
    if original_filename:
        ext = os.path.splitext(original_filename.lower())[1]
        if ext:
            suffix = ext

    # Create temporary video file
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_video_file:
        tmp_video_file.write(video_content)
        tmp_video_path = tmp_video_file.name
    
    try:
        # Open video file with explicit settings to prevent auto-rotation
        cap = cv2.VideoCapture(tmp_video_path)
        if not cap.isOpened():
            raise Exception("Failed to open video file")
        
        # Disable auto-rotation in OpenCV
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0 if cap.get(cv2.CAP_PROP_POS_MSEC) > 0 else 0.0
        
        # Calculate duration if not available
        if duration == 0.0 and fps > 0 and total_frames > 0:
            duration = total_frames / fps
        
        print(f"📹 Video Info: {total_frames} frames, {fps:.2f} FPS, {width}x{height}, {duration:.2f}s")
        print(f"📸 Extracting frames with interval: {frame_interval}")
        
        # Create output directory if not provided
        if not output_dir:
            output_dir = tempfile.mkdtemp()
        
        # Function to rotate frame (no rotation applied, returns original frame)
        def rotate_frame(frame, rotation_angle):
            # No rotation applied, return original frame
            return frame
        
        # Extract frames
        extracted_frames = []
        frame_idx = 0
        saved_frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Debug: Check frame dimensions against expected
            if frame.shape[0] != height or frame.shape[1] != width:
                print(f"⚠️  Frame {frame_idx} dimensions mismatch: expected {width}x{height}, got {frame.shape[1]}x{frame.shape[0]}")
            
            if frame_idx % frame_interval == 0:
                # Apply rotation to frame (no rotation actually applied)
                rotated_frame = rotate_frame(frame, 0)
                
                # Convert BGR to RGB for PIL compatibility
                frame_rgb = cv2.cvtColor(rotated_frame, cv2.COLOR_BGR2RGB)
                frame_path = os.path.join(output_dir, f"frame_{saved_frame_idx:04d}.png")
                cv2.imwrite(frame_path, cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
                extracted_frames.append(frame_path)
                saved_frame_idx += 1
            
            frame_idx += 1
        
        cap.release()
        
        print(f"✅ Extracted {len(extracted_frames)} frames from {total_frames} total frames")
        return extracted_frames, total_frames, fps, width, height, duration
    
    finally:
        # Clean up temporary video file
        if os.path.exists(tmp_video_path):
            os.remove(tmp_video_path)


def cleanup_temp_frames(output_dir):
    """
    清理 output_dir 中的临时帧文件 (frame_XXXX.png)
    保留 mask 目录和原始输入图片

    Args:
        output_dir: 输出目录路径
    """
    import glob

    if not os.path.exists(output_dir):
        return

    # 查找并删除所有 frame_XXXX.png 文件
    frame_pattern = os.path.join(output_dir, "frame_*.png")
    frame_files = glob.glob(frame_pattern)

    for frame_file in frame_files:
        try:
            os.remove(frame_file)
            print(f"🗑️  清理临时帧文件: {os.path.basename(frame_file)}")
        except Exception as e:
            print(f"⚠️  清理失败 {frame_file}: {e}")

    # 删除 input_video.mp4（如果存在）
    video_path = os.path.join(output_dir, "input_video.mp4")
    if os.path.exists(video_path):
        try:
            os.remove(video_path)
            print(f"🗑️  清理临时视频文件: input_video.mp4")
        except Exception as e:
            print(f"⚠️  清理失败 {video_path}: {e}")


def get_video_metadata(video_path):
    """
    Extract video metadata using OpenCV
    
    Args:
        video_path: Path to video file
        
    Returns:
        dict: Video metadata including frame_count, duration, fps, width, height
    """
    import cv2
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    try:
        # Get video metadata
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = frame_count / fps if fps > 0 else 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        return {
            "frame_count": frame_count,
            "duration": duration,
            "fps": fps,
            "width": width,
            "height": height
        }
    finally:
        cap.release()


def save_video_to_temp_file(video_content, original_filename=None):
    """
    Save video content to a temporary file

    Args:
        video_content: Video file content as bytes
        original_filename: Optional original filename; its extension is preserved
            so downstream tools (cv2, video_predictor) can pick the right decoder.
            Falls back to `.mp4` when not given.

    Returns:
        str: Path to temporary video file
    """
    import tempfile
    import os

    # Preserve original extension so cv2 / video_predictor can use the right codec.
    # .ts (MPEG-TS w/ MISB ST 0601 KLV for RTK) and .webm both fail when mislabelled
    # as .mp4.
    suffix = '.mp4'
    if original_filename:
        ext = os.path.splitext(original_filename.lower())[1]
        if ext:
            suffix = ext

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_video_file:
        tmp_video_file.write(video_content)
        tmp_video_path = tmp_video_file.name

    return tmp_video_path


def cleanup_temp_file(file_path):
    """
    Clean up temporary file
    
    Args:
        file_path: Path to temporary file
    """
    import os
    
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
            print(f"🗑️  Cleaned up temporary file: {file_path}")
        except Exception as e:
            print(f"⚠️  Failed to clean up temporary file {file_path}: {e}")

def is_video_file(filename):
    """
    Check if a file is a video file based on its extension
    
    Args:
        filename: File name to check
        
    Returns:
        bool: True if the file is a video file, False otherwise
    """
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm', '.ts']
    ext = os.path.splitext(filename.lower())[1]
    return ext in video_extensions

def create_transparent_mask(original_image, mask):
    """Create transparent background mask from original image and binary mask"""
    import cv2
    # Convert mask to numpy array
    if hasattr(mask, 'cpu'):
        mask_np = mask.cpu().numpy()
    else:
        mask_np = np.array(mask)
    
    # Ensure mask is 2D
    if len(mask_np.shape) == 3:
        mask_np = mask_np[0]
    
    # Convert to binary
    mask_bool = mask_np > 0.5
    
    # Create RGBA image
    # PIL Image.size returns (width, height), so assign directly without index
    width, height = original_image.size
    print(f"🎨 Creating transparent mask with image size: {width}x{height}")
    rgba_image = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    
    # Convert original image to RGBA
    original_rgba = original_image.convert('RGBA')
    
    # Ensure mask size matches image size
    mask_height, mask_width = mask_bool.shape
    print(f"🔍 Mask shape before adjustment: {mask_width}x{mask_height}")
    if mask_height != height or mask_width != width:
        # Resize mask to match image size
        print(f"🔄 Resizing mask from {mask_width}x{mask_height} to {width}x{height} to match image size")
        mask_resized = cv2.resize(mask_bool.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        mask_bool = mask_resized > 0.5
    
    # Apply mask
    for y in range(height):
        for x in range(width):
            if mask_bool[y, x]:
                pixel = original_rgba.getpixel((x, y))
                rgba_image.putpixel((x, y), (*pixel[:3], 255))
    
    return rgba_image

def save_mask_with_background(original_image, mask, output_path, background_color=(255, 255, 255, 0)):
    """Save mask with transparent or custom background"""
    transparent_mask = create_transparent_mask(original_image, mask)
    transparent_mask.save(output_path, 'PNG')
    return output_path

def process_points_json(points_str, image_size):
    """Process points JSON string to normalized coordinates"""
    if not points_str:
        return None
    
    try:
        points_list = json.loads(points_str)
        if not isinstance(points_list, list):
            return None
        
        width, height = image_size
        normalized_points = []
        for point in points_list:
            if len(point) >= 2:
                x, y = point[0], point[1]
                # Convert to normalized coordinates
                norm_x = x / width
                norm_y = y / height
                normalized_points.append([norm_x, norm_y])
        
        return normalized_points
    except:
        return None

def process_boxes_json(boxes_str, image_size):
    """Process boxes JSON string to normalized center coordinates"""
    if not boxes_str:
        return None
    
    try:
        boxes_list = json.loads(boxes_str)
        if not isinstance(boxes_list, list):
            return None
        
        width, height = image_size
        normalized_boxes = []
        for box in boxes_list:
            if len(box) >= 4:
                x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
                # Convert to center coordinates and normalize
                center_x = ((x1 + x2) / 2) / width
                center_y = ((y1 + y2) / 2) / height
                box_width = (x2 - x1) / width
                box_height = (y2 - y1) / height
                normalized_boxes.append([center_x, center_y, box_width, box_height])
        
        return normalized_boxes
    except:
        return None

# ============= Frontend Route =============

@app.get("/", response_class=HTMLResponse)
async def frontend():
    """Serve the main frontend page"""
    try:
        with open("/sam3_xy/sam3_xy/sam3/sam3API/sam3_frontend.html", "r", encoding="utf-8") as f:
            content = f.read()
        return HTMLResponse(content=content)
    except FileNotFoundError:
        return HTMLResponse(content="""
        <html>
        <body>
            <h1>SAM3 API Frontend</h1>
            <p>Frontend HTML file not found. Please ensure sam3_frontend.html exists.</p>
        </body>
        </html>
        """)

# ============= Core Segmentation Endpoints =============

@app.post("/segment/text")
async def segment_with_text(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    confidence_threshold: float = Form(0.5),
    frame_interval: int = Form(1)  # New parameter for video frame extraction interval
):
    """Segment objects using text prompts with enhanced error handling"""
    if not model_loaded:
        return JSONResponse({
            "success": False,
            "error": "SAM3模型未加载，请检查模型文件或网络连接",
            "error_code": "MODEL_NOT_LOADED",
            "demo_mode": True,
            "suggestion": "请稍后重试或联系管理员检查模型配置"
        }, status_code=503)
    
    if not prompt or len(prompt.strip()) == 0:
        return JSONResponse({
            "success": False,
            "error": "请提供有效的文字提示",
            "error_code": "EMPTY_PROMPT"
        }, status_code=400)
    
    try:
        # Read file content
        file_content = await image.read()
        
        # Create output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"./output/text_segment_{timestamp}"
        os.makedirs(output_dir, exist_ok=True)
        
        # Check if file is a video
        if is_video_file(image.filename):
            print(f"🎬 Processing video file: {image.filename}")
            
            # Check if video predictor is available
            if not video_predictor_loaded:
                return create_error_response(
                    "Video predictor not available. Please ensure all dependencies are installed.",
                    503,
                    "VIDEO_PREDICTOR_NOT_AVAILABLE"
                )
            
            # Use video tracker only
            print(f"🔄 Using video tracker with frame interval: {frame_interval}")
            
            # Call the video tracking function
            tracking_result = await process_video_with_tracking(file_content, prompt, frame_interval, output_dir, original_filename=image.filename)
            
            if tracking_result:
                # Update original filename in tracking result
                tracking_result["video_info"]["original_filename"] = image.filename
                print(f"✅ Video tracking completed successfully")
                return JSONResponse(tracking_result)
            else:
                return create_error_response(
                    "Video tracking failed",
                    500,
                    "VIDEO_TRACKING_FAILED"
                )
        else:
            # Regular image processing (existing logic)
            print(f"🖼️ Processing image file: {image.filename}")
            
            # Read and process image with disabled auto-rotation
            img = Image.open(io.BytesIO(file_content))
            # Disable auto-rotation by copying image (discards EXIF rotation info)
            img = img.copy()
            
            # Process with SAM3
            inference_state = processor.set_image(img)
            
            # Translate prompt if Chinese
            processed_prompt = process_prompt(prompt)
            output = processor.set_text_prompt(state=inference_state, prompt=processed_prompt)
            
            masks = output["masks"]
            boxes = output["boxes"]
            scores = output["scores"]
            
            if len(masks) == 0:
                return create_error_response("No objects detected with text prompt", 404, "NO_OBJECTS_DETECTED")
            
            # Create mask directory
            mask_dir = os.path.join(output_dir, "mask")
            os.makedirs(mask_dir, exist_ok=True)
            
            # Save results
            results = []
            for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
                # Save transparent mask with same name as original frame (frame_0.png for single image)
                mask_filename = "frame_0.png"
                mask_path = os.path.join(mask_dir, mask_filename)
                save_mask_with_background(img, mask, mask_path)
                
                results.append({
                    "mask_id": i,
                    "score": float(score),
                    "box": [float(x) for x in box] if box is not None else None,
                    "transparent_mask_url": f"/output/{os.path.basename(output_dir)}/mask/{mask_filename}"
                })
            
            return JSONResponse({
                "success": True,
                "prompt": prompt,
                "is_video": False,
                "total_masks": len(masks),
                "results": results,
                "output_dir": f"/output/{os.path.basename(output_dir)}"
            })
    
    except Exception as e:
        import traceback
        print(f"❌ Error in text segmentation: {str(e)}")
        traceback.print_exc()
        return create_error_response(f"Text segmentation failed: {str(e)}", 500, "TEXT_SEGMENTATION_FAILED")

@app.post("/segment/points")
async def segment_with_points(
    image: UploadFile = File(...),
    points: str = Form(...),
    is_positive: str = Form(...),
    confidence_threshold: float = Form(0.5),
    frame_interval: int = Form(1)  # New parameter for video frame extraction interval
):
    """Segment objects using point prompts"""
    if not model_loaded:
            return create_error_response("SAM3模型未加载，请检查模型文件或网络连接", 503, "MODEL_NOT_LOADED")
    
    try:
        # Read file content
        file_content = await image.read()
        
        # Create output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"./output/points_segment_{timestamp}"
        os.makedirs(output_dir, exist_ok=True)
        
        # Check if file is a video
        if is_video_file(image.filename):
            print(f"🎬 Processing video file: {image.filename}")
            
            # Process points and is_positive
            points_list = json.loads(points)
            is_positive_list = json.loads(is_positive)
            
            # Check if video predictor is available
            if not video_predictor_loaded:
                return create_error_response(
                    "Video predictor not available. Please ensure all dependencies are installed.",
                    503,
                    "VIDEO_PREDICTOR_NOT_AVAILABLE"
                )
            
            # Use video tracker with point prompts
            print(f"🔄 Using video tracker with point prompts and frame interval: {frame_interval}")
            
            # Call the video tracking function with points
            tracking_result = await process_video_with_points_tracking(
                file_content, points_list, is_positive_list, frame_interval, output_dir,
                original_filename=image.filename
            )
            
            if tracking_result:
                # Update original filename in tracking result
                tracking_result["video_info"]["original_filename"] = image.filename
                print(f"✅ Video tracking with points completed successfully")
                return JSONResponse(tracking_result)
            else:
                return create_error_response(
                    "Video tracking with points failed",
                    500,
                    "VIDEO_TRACKING_FAILED"
                )
        else:
            # Regular image processing (existing logic)
            print(f"🖼️ Processing image file: {image.filename}")
            
            # Read and process image with disabled auto-rotation
            img = Image.open(io.BytesIO(file_content))
            # Disable auto-rotation by copying image (discards EXIF rotation info)
            img = img.copy()
            
            # Process points
            points_list = json.loads(points)
            is_positive_list = json.loads(is_positive)
            
            # Convert to absolute coordinates
            width, height = img.size
            abs_points = [[int(x * width), int(y * height)] for x, y in points_list]
            
            # Process with SAM3
            inference_state = processor.set_image(img)
            output = processor.add_geometric_prompt(
                state=inference_state,
                points=abs_points,
                is_positive=is_positive_list
            )
            
            masks = output["masks"]
            boxes = output["boxes"]
            scores = output["scores"]
            
            if len(masks) == 0:
                return create_error_response("No objects detected with point prompts", 404, "NO_OBJECTS_DETECTED")
            
            # Create mask directory
            mask_dir = os.path.join(output_dir, "mask")
            os.makedirs(mask_dir, exist_ok=True)
            
            # Save results
            results = []
            for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
                # Save transparent mask with same name as original frame (frame_0.png for single image)
                mask_filename = "frame_0.png"
                mask_path = os.path.join(mask_dir, mask_filename)
                save_mask_with_background(img, mask, mask_path)
                
                results.append({
                    "mask_id": i,
                    "score": float(score),
                    "box": [float(x) for x in box] if box is not None else None,
                    "transparent_mask_url": f"/output/{os.path.basename(output_dir)}/mask/{mask_filename}"
                })
            
            return JSONResponse({
                "success": True,
                "points": points_list,
                "is_positive": is_positive_list,
                "is_video": False,
                "total_masks": len(masks),
                "results": results,
                "output_dir": f"/output/{os.path.basename(output_dir)}"
            })
    
    except Exception as e:
        import traceback
        print(f"❌ Error in point segmentation: {str(e)}")
        traceback.print_exc()
        return create_error_response(f"Point segmentation failed: {str(e)}", 500, "POINT_SEGMENTATION_FAILED")

@app.post("/segment/boxes")
async def segment_with_boxes(
    image: UploadFile = File(...),
    boxes: str = Form(...),
    confidence_threshold: float = Form(0.5),
    frame_interval: int = Form(1)  # New parameter for video frame extraction interval
):
    """Segment objects using bounding box prompts"""
    if not model_loaded:
        return create_error_response("SAM3模型未加载，请检查模型文件或网络连接", 503, "MODEL_NOT_LOADED")
    
    try:
        # Read file content
        file_content = await image.read()
        
        # Create output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"./output/boxes_segment_{timestamp}"
        os.makedirs(output_dir, exist_ok=True)
        
        # Check if file is a video
        if is_video_file(image.filename):
            print(f"🎬 Processing video file: {image.filename}")
            
            # Process boxes
            boxes_list = json.loads(boxes)
            
            # Check if video predictor is available
            if not video_predictor_loaded:
                return create_error_response(
                    "Video predictor not available. Please ensure all dependencies are installed.",
                    503,
                    "VIDEO_PREDICTOR_NOT_AVAILABLE"
                )
            
            # Use video tracker with box prompts
            print(f"🔄 Using video tracker with box prompts and frame interval: {frame_interval}")
            
            # Call the video tracking function with boxes
            tracking_result = await process_video_with_boxes_tracking(
                file_content, boxes_list, frame_interval, output_dir, original_filename=image.filename
            )
            
            if tracking_result:
                # Update original filename in tracking result
                tracking_result["video_info"]["original_filename"] = image.filename
                print(f"✅ Video tracking with boxes completed successfully")
                return JSONResponse(tracking_result)
            else:
                return create_error_response(
                    "Video tracking with boxes failed",
                    500,
                    "VIDEO_TRACKING_FAILED"
                )
        else:
            # Regular image processing (existing logic)
            print(f"🖼️ Processing image file: {image.filename}")
            
            # Read and process image with disabled auto-rotation
            img = Image.open(io.BytesIO(file_content))
            # Disable auto-rotation by copying image (discards EXIF rotation info)
            img = img.copy()
            
            # Process boxes
            boxes_list = json.loads(boxes)
            
            # Convert to absolute coordinates
            width, height = img.size
            abs_boxes = []
            for box in boxes_list:
                center_x, center_y, box_w, box_h = box
                x1 = int((center_x - box_w/2) * width)
                y1 = int((center_y - box_h/2) * height)
                x2 = int((center_x + box_w/2) * width)
                y2 = int((center_y + box_h/2) * height)
                abs_boxes.append([x1, y1, x2, y2])
            
            # Process with SAM3
            inference_state = processor.set_image(img)
            output = processor.add_geometric_prompt(
                state=inference_state,
                boxes=abs_boxes
            )
            
            masks = output["masks"]
            boxes = output["boxes"]
            scores = output["scores"]
            
            if len(masks) == 0:
                return create_error_response("No objects detected with box prompts", 404, "NO_OBJECTS_DETECTED")
            
            # Create mask directory
            mask_dir = os.path.join(output_dir, "mask")
            os.makedirs(mask_dir, exist_ok=True)
            
            # Save results
            results = []
            for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
                # Save transparent mask with same name as original frame (frame_0.png for single image)
                mask_filename = "frame_0.png"
                mask_path = os.path.join(mask_dir, mask_filename)
                save_mask_with_background(img, mask, mask_path)
                
                results.append({
                    "mask_id": i,
                    "score": float(score),
                    "box": [float(x) for x in box] if box is not None else None,
                    "transparent_mask_url": f"/output/{os.path.basename(output_dir)}/mask/{mask_filename}"
                })
            
            return JSONResponse({
                "success": True,
                "input_boxes": boxes_list,
                "is_video": False,
                "total_masks": len(masks),
                "results": results,
                "output_dir": f"/output/{os.path.basename(output_dir)}"
            })
    
    except Exception as e:
        import traceback
        print(f"❌ Error in box segmentation: {str(e)}")
        traceback.print_exc()
        return create_error_response(f"Box segmentation failed: {str(e)}", 500, "BOX_SEGMENTATION_FAILED")

@app.post("/segment/folder")
async def segment_folder(
    files: List[UploadFile] = File(...),
    prompt: str = Form(""),
    points: str = Form(""),
    is_positive: str = Form(""),
    frame_interval: int = Form(1)
):
    """
    Segment image folder: convert images to video, then track with SAM3

    Args:
        files: List of image files (or ZIP files containing images)
        prompt: Text prompt for segmentation (optional)
        points: JSON string of points for first frame selection (optional)
        is_positive: JSON string of point labels (optional)
        frame_interval: Frame interval for processing

    Returns:
        JSON response with tracking results
    """
    if not model_loaded:
        return create_error_response("SAM3模型未加载", 503, "MODEL_NOT_LOADED")

    if not video_predictor_loaded:
        return create_error_response("Video predictor不可用", 503, "VIDEO_PREDICTOR_NOT_AVAILABLE")

    try:
        import zipfile
        import io
        from pathlib import Path

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"./output/folder_segment_{timestamp}"
        os.makedirs(output_dir, exist_ok=True)

        # Extract and collect image paths
        image_paths = []
        temp_dir = tempfile.mkdtemp()

        for file in files:
            content = await file.read()
            filename = file.filename.lower()

            # Handle ZIP files
            if filename.endswith('.zip'):
                print(f"Extracting ZIP file: {file.filename}")
                with zipfile.ZipFile(io.BytesIO(content), 'r') as zf:
                    zf.extractall(temp_dir)
            else:
                # Save individual image file
                ext = Path(file.filename).suffix.lower()
                if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
                    img_path = os.path.join(temp_dir, file.filename)
                    with open(img_path, 'wb') as f:
                        f.write(content)
                    image_paths.append(img_path)

        # Collect all images from temp directory
        if not image_paths:
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp']:
                image_paths.extend(glob.glob(os.path.join(temp_dir, ext)))

        if not image_paths:
            return create_error_response("未找到图片文件", 400, "NO_IMAGES_FOUND")

        # Sort images by name
        image_paths.sort()
        print(f"Found {len(image_paths)} images")

        # Extract original filenames for naming masks
        # Use original filename without extension as the base name
        original_names = []
        for idx, img_path in enumerate(image_paths):
            # Get original filename without extension for mask naming
            original_name = os.path.splitext(os.path.basename(img_path))[0]
            original_names.append(original_name)
            # Copy to output directory with original filename
            ext = os.path.splitext(img_path)[1]
            dest_path = os.path.join(output_dir, f"{original_name}{ext}")
            shutil.copy2(img_path, dest_path)
            # Update image_paths to point to the renamed file in output_dir
            image_paths[idx] = dest_path
            print(f"  Original image: {original_name}{ext}")

        print(f"Original image names for mask naming: {original_names[:5]}...")

        # Convert images to video
        video_path = os.path.join(output_dir, "input_video.mp4")
        images_to_video(image_paths, video_path, fps=30)

        # Read video content
        with open(video_path, 'rb') as f:
            video_content = f.read()

        # Process with SAM3 video tracker
        # folder path always builds input_video.mp4 → that's what we forward as
        # original_filename so the temp file gets a matching .mp4 suffix.
        if prompt:
            print(f"Processing folder with text prompt: {prompt}")
            result = await process_video_with_tracking(
                video_content, prompt, frame_interval, output_dir, original_names,
                original_filename="input_video.mp4"
            )
        elif points:
            print(f"Processing folder with points: {points}")
            points_list = json.loads(points)
            is_positive_list = json.loads(is_positive) if is_positive else [1] * len(points_list)

            import torch
            points_tensor = torch.tensor(points_list, dtype=torch.float32)
            labels_tensor = torch.tensor(is_positive_list, dtype=torch.int32)

            result = await process_video_with_points_tracking(
                video_content, points_tensor, labels_tensor, frame_interval, output_dir,
                original_names, original_filename="input_video.mp4"
            )
        else:
            return create_error_response("需要提供prompt或points参数", 400, "NO_PROMPT")

        # Cleanup temp directory
        shutil.rmtree(temp_dir, ignore_errors=True)

        if result:
            # Extract results directly from result (not from tracking_info)
            results = result.get("results", [])
            tracking_info = result.get("tracking_info", {})

            return JSONResponse({
                "success": True,
                "image_count": len(image_paths),
                "prompt": prompt or points,
                "is_video": True,
                "output_dir": f"/output/{os.path.basename(output_dir)}",
                "video_info": result.get("video_info", {}),
                "tracking_info": tracking_info,
                "results": results  # Add results for frontend compatibility
            })

        # Check for Triton CUDA kernel error
        error_msg = "Folder processing failed"
        return create_error_response(
            f"{error_msg}. Note: SAM3 model may have issues with very high resolution images (e.g., 3840x2160). "
            "Try resizing images to smaller resolution before processing.",
            500,
            "PROCESSING_FAILED"
        )

    except Exception as e:
        import traceback
        error_msg = str(e)
        print(f"Error in folder segmentation: {error_msg}")
        traceback.print_exc()

        # Check for Triton CUDA kernel error (image resolution too large)
        if "Triton Error [CUDA]: invalid argument" in error_msg or "connected_components_triton" in error_msg:
            return create_error_response(
                "Image resolution too large for SAM3 model. "
                "The Triton CUDA kernel has limitations with high-resolution images. "
                "Please resize images to smaller resolution (e.g., 1920x1080 or lower) before processing.",
                500,
                "IMAGE_RESOLUTION_TOO_LARGE"
            )

        return create_error_response(f"Folder segmentation failed: {error_msg}", 500, "FOLDER_SEGMENTATION_FAILED")

# ============= Mask Download Endpoint =============

@app.post("/get_video_info")
async def get_video_info(
    image: UploadFile = File(...),
    frame_interval: int = Form(1)
):
    """Get video information including total frames"""
    try:
        # Read file content
        file_content = await image.read()
        
        # Check if file is a video
        if not is_video_file(image.filename):
            raise HTTPException(400, "File is not a video file")
        
        # Get video metadata without extracting all frames
        temp_video_path = save_video_to_temp_file(file_content, image.filename)
        video_metadata = get_video_metadata(temp_video_path)
        cleanup_temp_file(temp_video_path)
        
        if not video_metadata:
            raise HTTPException(500, "Failed to get video metadata")
        
        total_frames = video_metadata["frame_count"]
        fps = video_metadata["fps"]
        duration = video_metadata["duration"]
        width = video_metadata["width"]
        height = video_metadata["height"]
        
        return JSONResponse({
            "success": True,
            "video_info": {
                "original_filename": image.filename,
                "total_frames": total_frames,
                "duration": duration,
                "fps": fps,
                "resolution": f"{width}x{height}",
                "frame_interval": frame_interval
            }
        })
    except Exception as e:
        print(f"❌ Error in get_video_info: {str(e)}")
        traceback.print_exc()
        raise HTTPException(500, f"Get video info failed: {str(e)}")

@app.post("/download/masks")
async def download_masks(
    image: UploadFile = File(...),
    mask_data: str = Form(...),  # JSON with mask results
    format: str = Form("png"),  # png or zip
    download_type: str = Form("masks")  # masks or original_frames
):
    """Download transparent background masks or original frames"""
    try:
        mask_results = json.loads(mask_data)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if format == "zip":
            # Create ZIP file
            if download_type == "masks":
                # Download all masks
                zip_path = f"./output/masks_{timestamp}.zip"
                filename = f"masks_{timestamp}.zip"
                
                with zipfile.ZipFile(zip_path, 'w') as zipf:
                    for result in mask_results:
                        # Get mask path
                        mask_url = result["transparent_mask_url"]
                        mask_path = f".{mask_url}"
                        mask_filename = os.path.basename(mask_url)
                        
                        if os.path.exists(mask_path):
                            # Generate consistent filename: frame_{num}.png
                            if mask_filename.startswith("frame_"):
                                # For video frames, extract frame number without .png suffix
                                frame_num_part = mask_filename.split("_")[1]
                                frame_num = frame_num_part.rsplit('.', 1)[0]  # Remove .png suffix
                                output_filename = f"frame_{frame_num}.png"
                                zipf.write(mask_path, output_filename)
                            else:
                                # For single image, use consistent naming
                                zipf.write(mask_path, "frame_0000.png")
            else:
                # Download all original frames
                zip_path = f"./output/original_frames_{timestamp}.zip"
                filename = f"original_frames_{timestamp}.zip"
                
                with zipfile.ZipFile(zip_path, 'w') as zipf:
                    for result in mask_results:
                        # Get mask URL and derive original frame filename
                        mask_url = result["transparent_mask_url"]
                        mask_filename = os.path.basename(mask_url)
                        
                        # Extract task output directory from mask URL (e.g., /output/text_segment_20251231_100000/mask/frame_0000.png -> text_segment_20251231_100000)
                        mask_dir = os.path.dirname(mask_url)
                        # Get parent directory of mask directory, which is the task output directory
                        task_dir = os.path.dirname(mask_dir)
                        dir_name = os.path.basename(task_dir)
                        
                        if mask_filename.startswith("frame_"):
                            # For video frames
                            # Extract frame number from mask filename, removing .png suffix
                            frame_num_part = mask_filename.split("_")[1]
                            frame_num = frame_num_part.rsplit('.', 1)[0]  # Remove .png suffix
                            original_frame_filename = f"frame_{frame_num}.png"
                        else:
                            # For single image, original frame is named frame_0.png
                            original_frame_filename = "frame_0.png"
                        
                        # Original frames are stored directly in the output directory, not in mask subdirectory
                        original_frame_path = f"./output/{dir_name}/{original_frame_filename}"
                        output_filename = original_frame_filename  # Use consistent filename
                        
                        if os.path.exists(original_frame_path):
                            # Add original frame to zip
                            zipf.write(original_frame_path, output_filename)
                        else:
                            # Skip if original frame doesn't exist
                            print(f"⚠️  Original frame not found: {original_frame_path}")
            
            return FileResponse(
                zip_path,
                media_type='application/zip',
                filename=filename
            )
        
        else:
            # Return first mask or original frame as individual file
            if mask_results:
                if download_type == "masks":
                    # Return mask
                    mask_url = mask_results[0]["transparent_mask_url"]
                    mask_path = f".{mask_url}"  # Use full path
                    mask_filename = os.path.basename(mask_url)
                    
                    if os.path.exists(mask_path):
                        # Generate consistent filename: frame_{num}.png
                        if mask_filename.startswith("frame_"):
                            # For video frames, extract frame number without .png suffix
                            frame_num_part = mask_filename.split("_")[1]
                            frame_num = frame_num_part.rsplit('.', 1)[0]  # Remove .png suffix
                            output_filename = f"frame_{frame_num}.png"
                        else:
                            # For single image, use consistent naming
                            output_filename = "frame_0000.png"
                        return FileResponse(
                            mask_path,
                            media_type='image/png',
                            filename=output_filename
                        )
                else:
                    # Return original frame
                    mask_url = mask_results[0]["transparent_mask_url"]
                    mask_filename = os.path.basename(mask_url)
                    
                    # Extract task output directory from mask URL
                    mask_dir = os.path.dirname(mask_url)
                    # Get parent directory of mask directory, which is the task output directory
                    task_dir = os.path.dirname(mask_dir)
                    dir_name = os.path.basename(task_dir)
                    
                    if mask_filename.startswith("frame_"):
                        # For video frames
                        # Extract frame number from mask filename, removing .png suffix
                        frame_num_part = mask_filename.split("_")[1]
                        frame_num = frame_num_part.rsplit('.', 1)[0]  # Remove .png suffix
                        original_frame_filename = f"frame_{frame_num}.png"
                    else:
                        # For single image
                        original_frame_filename = "frame_0.png"
                    
                    # Original frames are stored directly in the output directory
                    original_frame_path = f"./output/{dir_name}/{original_frame_filename}"
                    output_filename = original_frame_filename  # Use consistent filename
                    
                    if os.path.exists(original_frame_path):
                        return FileResponse(
                            original_frame_path,
                            media_type='image/png',
                            filename=output_filename
                        )
            
            raise HTTPException(404, "No files found for download")
    
    except Exception as e:
        print(f"❌ Download failed: {str(e)}")
        import traceback
        traceback.print_exc()
# ============= Folder Management Endpoints =============

@app.get("/api/status")
async def api_status():
    """Detailed API status with system information"""
    return JSONResponse({
        "api_version": "2.0.0",
        "sam3_model": {
            "loaded": model_loaded,
            "error": model_error,
            "device": str(device),
            "torch_version": torch.__version__
        },
        "video_predictor": {
            "loaded": video_predictor_loaded,
            "error": video_predictor_error,
        },
        "system_info": {
            "cuda_available": torch.cuda.is_available(),
            "memory_info": {
                "cuda": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0,
                "allocated": torch.cuda.memory_allocated() if torch.cuda.is_available() else 0,
                "cached": torch.cuda.memory_reserved() if torch.cuda.is_available() else 0
            }
        },
        "available_endpoints": [
            "/segment/text - 文字提示分割",
            "/segment/points - 点提示分割",
            "/segment/boxes - 框提示分割",
            "/segment/folder - 文件夹图片分割",
            "/video/start_session - 启动视频会话",
            "/video/add_prompt - 添加视频提示",
            "/video/propagate - 传播视频分割结果",
            "/video/remove_object - 移除视频中的对象",
            "/video/reset_session - 重置视频会话",
            "/video/close_session - 关闭视频会话",
            "/download/masks - 掩膜下载"
        ],
        "demo_mode": not model_loaded,
        "timestamp": datetime.now().isoformat()
    })

# ============= Video Functionality Endpoints =============

@app.post("/video/start_session")
async def video_start_session(
    video: UploadFile = File(...)
):
    """
    Initialize video session
    
    Args:
        video: Video file to process
        
    Returns:
        Session ID for further operations
    """
    if not video_predictor_loaded:
        return create_error_response("Video predictor not loaded", 503, "VIDEO_PREDICTOR_NOT_LOADED")
    
    try:
        # Save uploaded video to temp file
        video_content = await video.read()
        temp_video_path = save_video_to_temp_file(video_content, video.filename)
        
        # Start session using official API
        response = video_predictor.handle_request(
            request=dict(
                type="start_session",
                resource_path=temp_video_path,
            )
        )
        
        # Extract video metadata
        video_info = get_video_metadata(temp_video_path)
        
        # If metadata extraction failed, provide default values
        if not video_info:
            video_info = {
                "frame_count": 0,
                "duration": 0,
                "fps": 0,
                "width": 0,
                "height": 0
            }
        
        return JSONResponse({
            "success": True,
            "session_id": response["session_id"],
            "message": "Video session started successfully",
            "video_info": video_info
        })
    except Exception as e:
        return create_error_response(f"Failed to start session: {str(e)}", 500, "START_SESSION_FAILED")
    finally:
        if 'temp_video_path' in locals() and os.path.exists(temp_video_path):
            cleanup_temp_file(temp_video_path)


@app.post("/video/add_prompt")
async def video_add_prompt(
    session_id: str = Form(...),
    frame_idx: int = Form(...),
    text: Optional[str] = Form(None),
    points: Optional[str] = Form(None),
    point_labels: Optional[str] = Form(None),
    boxes: Optional[str] = Form(None),
    obj_id: Optional[int] = Form(None)
):
    """
    Add prompt to specified frame
    
    Args:
        session_id: Session ID
        frame_idx: Frame index
        text: Text prompt (for text type)
        points: Point coordinates (format: JSON array)
        point_labels: Point labels (format: JSON array)
        boxes: Box coordinates (format: JSON array)
        obj_id: Object ID (optional)
        
    Returns:
        Segmentation result for the frame
    """
    if not video_predictor_loaded:
        return create_error_response("Video predictor not loaded", 503, "VIDEO_PREDICTOR_NOT_LOADED")
    
    try:
        # Parse prompt data
        prompt_kwargs = {"obj_id": obj_id}
        
        if text:
            prompt_kwargs["text"] = text
        
        if points:
            points_list = json.loads(points)
            prompt_kwargs["points"] = points_list
        
        if point_labels:
            labels_list = json.loads(point_labels)
            prompt_kwargs["point_labels"] = labels_list
        
        if boxes:
            boxes_list = json.loads(boxes)
            prompt_kwargs["bounding_boxes"] = boxes_list
        
        # Add prompt using official API
        response = video_predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=frame_idx,
                **prompt_kwargs
            )
        )
        
        # Convert NumPy objects to native Python types for JSON serialization
        serializable_response = convert_numpy_to_native(response)
        
        return JSONResponse({
            "success": True,
            "session_id": session_id,
            "frame_index": serializable_response["frame_index"],
            "outputs": serializable_response["outputs"]
        })
    except Exception as e:
        return create_error_response(f"Failed to add prompt: {str(e)}", 500, "ADD_PROMPT_FAILED")


@app.post("/video/propagate")
async def video_propagate(
    session_id: str = Form(...),
    start_frame_idx: int = Form(0),
    propagation_direction: str = Form("forward")
):
    """
    Propagate tracking results through video
    
    Args:
        session_id: Session ID
        start_frame_idx: Starting frame index
        propagation_direction: Propagation direction (forward/backward/both)
        
    Returns:
        Streaming response with frame-by-frame results
    """
    if not video_predictor_loaded:
        return create_error_response("Video predictor not loaded", 503, "VIDEO_PREDICTOR_NOT_LOADED")
    
    try:
        # Stream results using official API
        async def generate_stream():
            for response in video_predictor.handle_stream_request(
                request=dict(
                    type="propagate_in_video",
                    session_id=session_id,
                    propagation_direction=propagation_direction,
                    start_frame_index=start_frame_idx,
                )
            ):
                # Convert numpy arrays to native types for JSON serialization
                serializable_response = convert_numpy_to_native(response)
                yield json.dumps(serializable_response) + "\n"
        
        from fastapi.responses import StreamingResponse
        return StreamingResponse(
            generate_stream(),
            media_type="application/json"
        )
    except Exception as e:
        return create_error_response(f"Propagation failed: {str(e)}", 500, "PROPAGATION_FAILED")


@app.post("/video/remove_object")
async def video_remove_object(
    session_id: str = Form(...),
    obj_id: int = Form(...)
):
    """
    Remove tracked object
    
    Args:
        session_id: Session ID
        obj_id: Object ID to remove
        
    Returns:
        Success status
    """
    if not video_predictor_loaded:
        return create_error_response("Video predictor not loaded", 503, "VIDEO_PREDICTOR_NOT_LOADED")
    
    try:
        # Remove object using official API
        response = video_predictor.handle_request(
            request=dict(
                type="remove_object",
                session_id=session_id,
                obj_id=obj_id,
            )
        )
        
        return JSONResponse({
            "success": True,
            "obj_id": obj_id,
            "message": "Object removed successfully"
        })
    except Exception as e:
        return create_error_response(f"Failed to remove object: {str(e)}", 500, "REMOVE_OBJECT_FAILED")


@app.post("/video/reset_session")
async def video_reset_session(
    session_id: str = Form(...)
):
    """
    Reset session to initial state
    
    Args:
        session_id: Session ID
        
    Returns:
        Success status
    """
    if not video_predictor_loaded:
        return create_error_response("Video predictor not loaded", 503, "VIDEO_PREDICTOR_NOT_LOADED")
    
    try:
        # Reset session using official API
        response = video_predictor.handle_request(
            request=dict(
                type="reset_session",
                session_id=session_id,
            )
        )
        
        return JSONResponse({
            "success": True,
            "message": "Session reset successfully"
        })
    except Exception as e:
        return create_error_response(f"Failed to reset session: {str(e)}", 500, "RESET_SESSION_FAILED")


@app.post("/video/close_session")
async def video_close_session(
    session_id: str = Form(...)
):
    """
    Close session and release resources
    
    Args:
        session_id: Session ID
        
    Returns:
        Success status
    """
    if not video_predictor_loaded:
        return create_error_response("Video predictor not loaded", 503, "VIDEO_PREDICTOR_NOT_LOADED")
    
    try:
        # Close session using official API
        response = video_predictor.handle_request(
            request=dict(
                type="close_session",
                session_id=session_id,
            )
        )
        
        return JSONResponse({
            "success": True,
            "message": "Session closed successfully"
        })
    except Exception as e:
        return create_error_response(f"Failed to close session: {str(e)}", 500, "CLOSE_SESSION_FAILED")


# ============= Folder Management Endpoints =============

@app.delete("/delete/{task_id}")
async def delete_folder_by_task_id(task_id: str):
    """
    Delete a folder by task ID
    
    Args:
        task_id: The timestamp part of the folder name (YYYYMMDD_HHMMSS)
        
    Returns:
        JSON response with deletion status
    """
    import shutil
    
    # Base output directory
    base_output_dir = "./output"
    
    try:
        # Check if base directory exists
        if not os.path.exists(base_output_dir):
            return JSONResponse({
                "success": False,
                "error": "Output directory not found",
                "error_code": "DIRECTORY_NOT_FOUND"
            }, status_code=404)
        
        # Find all folders containing the task_id
        matching_folders = []
        for item in os.listdir(base_output_dir):
            item_path = os.path.join(base_output_dir, item)
            if os.path.isdir(item_path) and task_id in item:
                matching_folders.append(item_path)
        
        if not matching_folders:
            return JSONResponse({
                "success": False,
                "error": f"No folders found with task ID: {task_id}",
                "error_code": "FOLDER_NOT_FOUND"
            }, status_code=404)
        
        # Delete matching folders
        deleted_folders = []
        for folder_path in matching_folders:
            shutil.rmtree(folder_path)
            deleted_folders.append(os.path.basename(folder_path))
        
        return JSONResponse({
            "success": True,
            "message": "Folders deleted successfully",
            "deleted_folders": deleted_folders,
            "task_id": task_id
        })
        
    except PermissionError:
        return JSONResponse({
            "success": False,
            "error": "Permission denied when deleting folders",
            "error_code": "PERMISSION_DENIED"
        }, status_code=403)
    except Exception as e:
        return JSONResponse({
            "success": False,
            "error": f"An error occurred: {str(e)}",
            "error_code": "INTERNAL_ERROR"
        }, status_code=500)


# ============= End of File =============