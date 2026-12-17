"""
SAM3D 3D模型生成API
基于demo.py和batch_process.py开发的功能完善的3D文件生成API
支持单目标处理和批量处理两种工作模式
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
import os
import sys
import shutil
import subprocess
import uuid
from datetime import datetime
from PIL import Image
import io
import json

# ============ 1. 初始化与配置 ============

app = FastAPI(
    title="SAM3D 3D模型生成API",
    description="基于SAM3D的3D模型生成API，支持单目标处理和批量处理两种模式",
    version="1.0.0"
)

# CORS设置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 路径配置
BASE_DIR = "/home/yons/container2"
SAM3D_DIR = os.path.join(BASE_DIR, "sam-3d-object/sam-3d-objects")
CONFIG_PATH = os.path.join(SAM3D_DIR, "sam-3d-objects/checkpoints/pipeline.yaml")
WORKING_DIR = os.path.join(BASE_DIR, "shared/data")

# 确保工作目录存在
os.makedirs(WORKING_DIR, exist_ok=True)

# ============ 2. 数据模型定义 ============

class SingleGenerationRequest(BaseModel):
    """单目标3D生成请求"""
    image_path: str
    mask_path: str
    output_name: str = "single_3d_model"
    config_path: str = CONFIG_PATH
    seed: int = 42
    compile: bool = False

class BatchGenerationRequest(BaseModel):
    """批量3D生成请求"""
    input_dir: str
    output_dir: str
    output_prefix: str = "batch_3d_model"
    config_path: str = CONFIG_PATH
    seed: int = 42
    compile: bool = False

class GenerationResponse(BaseModel):
    """生成响应"""
    success: bool
    message: str
    output_path: Optional[str] = None
    error: Optional[str] = None
    processing_time: Optional[float] = None
    task_id: str

# ============ 3. 辅助函数 ============

def get_absolute_path(path: str) -> str:
    """获取绝对路径"""
    if os.path.isabs(path):
        return path
    return os.path.abspath(path)

def validate_paths(*paths) -> bool:
    """验证路径是否存在"""
    for path in paths:
        if not os.path.exists(path):
            return False
    return True

def create_working_session() -> str:
    """创建工作会话目录"""
    session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    session_dir = os.path.join(WORKING_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)
    return session_dir

def run_single_generation(image_path: str, mask_path: str, output_path: str, 
                         config_path: str, seed: int = 42, compile: bool = False) -> Dict:
    """
    运行单目标3D生成（基于demo.py）
    """
    try:
        # 转换为绝对路径，确保PIL能够正确识别文件
        image_path = os.path.abspath(image_path)
        mask_path = os.path.abspath(mask_path)
        output_path = os.path.abspath(output_path)
        config_path = os.path.abspath(config_path)
        
        # 验证文件存在性
        if not os.path.exists(image_path):
            raise Exception(f"Image file not found: {image_path}")
        if not os.path.exists(mask_path):
            raise Exception(f"Mask file not found: {mask_path}")
        if not os.path.exists(config_path):
            raise Exception(f"Config file not found: {config_path}")
        
        # 创建Python脚本内容
        # 使用正则表达式提取mask文件名中的数字部分
        import re
        mask_basename = os.path.basename(mask_path).split('.')[0]
        # 处理"0.png"这种简单格式的mask文件名
        if mask_basename.isdigit():
            mask_index = int(mask_basename)
        else:
            match = re.search(r'\d+', mask_basename)
            mask_index = int(match.group()) if match else 0
        
        script_content = f"""
import sys
import os
import traceback
import numpy as np
from PIL import Image

# 添加路径
sys.path.insert(0, "{SAM3D_DIR}")
sys.path.append(os.path.join("{SAM3D_DIR}", "notebook"))
from inference import Inference, load_image

# 自定义mask加载函数，处理"0.png"格式的mask文件
def load_mask_from_path(mask_path):
    "Load mask from a single file path"
    mask = Image.open(mask_path)
    # Convert to grayscale if needed
    if mask.mode != 'L':
        mask = mask.convert('L')
    # Convert to numpy array and binarize
    mask_np = np.array(mask)
    # Binarize the mask
    mask_np = (mask_np > 128).astype(np.uint8)
    return mask_np

# 加载模型
config_path = "{config_path}"
inference = Inference(config_path, compile={compile})

# 加载图像和掩码
image = load_image("{image_path}")
mask = load_mask_from_path("{mask_path}")

# 设置seed
seed = {seed}

# 运行模型并导出Gaussian Splat
try:
    print("Before calling inference()")
    print("Image type:", type(image))
    print("Image shape:", getattr(image, 'shape', 'unknown'))
    print("Mask type:", type(mask))
    print("Mask shape:", getattr(mask, 'shape', 'unknown'))
    print("Seed:", seed)
    
    # 运行inference
    output = inference(image, mask, seed=seed)
    
    print("After calling inference()")
    print("inference() returned successfully")
    print("Output type:", type(output))
    if isinstance(output, dict):
        print("Output dictionary keys:", output.keys())
    else:
        print("Output is not a dictionary")
    
    # 导出Gaussian Splat
    output_path = "{output_path}"
    print('Attempting to save PLY file to:', output_path)
    
    # Check if 'gaussian' exists in output
    if isinstance(output, dict):
        if 'gaussian' not in output:
            # 尝试使用'gs'键（如果存在）
            if 'gs' in output:
                print("Using 'gs' key instead of 'gaussian'")
                gaussian_obj = output["gs"]
            else:
                raise ValueError('Output missing "gaussian" or "gs" key. Available keys:', output.keys())
        else:
            print('Using "gaussian" key')
            if isinstance(output["gaussian"], list) and len(output["gaussian"]) > 0:
                gaussian_obj = output["gaussian"][0]
            else:
                gaussian_obj = output["gaussian"]
    else:
        raise ValueError('Output is not a dictionary, cannot access gaussian/gs key')
    
    print('Type of gaussian object:', type(gaussian_obj))
    print('Does gaussian object have save_ply method:', "save_ply" in dir(gaussian_obj))
    
    gaussian_obj.save_ply(output_path)
    
    # Verify the file was created
    if not os.path.exists(output_path):
        raise RuntimeError('PLY file was not created at', output_path, 'after calling save_ply')
    
    print('SUCCESS: PLY file created successfully. Size:', os.path.getsize(output_path), 'bytes')
    
    # 验证文件是否已创建
    if os.path.exists(output_path):
        print('SUCCESS: PLY file created successfully. Size:', os.path.getsize(output_path), 'bytes')
    else:
        print('WARNING: PLY file not found after save operation')
        
except Exception as e:
    print('ERROR: 模型生成或保存失败 -', str(e))
    print('Exception type:', type(e))
    print('Traceback:', traceback.format_exc())
    raise e
"""
        
        # 移除多余的占位符替换，因为output_path已经在f-string中正确替换
        
        # 保存临时脚本
        script_dir = os.path.dirname(output_path)
        script_path = os.path.join(script_dir, "single_generation.py")
        
        # 确保目录存在
        os.makedirs(script_dir, exist_ok=True)
        
        try:
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(script_content)
            print(f"Script file created successfully. Size: {os.path.getsize(script_path)} bytes")
            print(f"Script path: {script_path}")
        except Exception as e:
            print(f"ERROR: Failed to write script file: {str(e)}")
            print(f"Script directory: {script_dir}")
            print(f"Script path: {script_path}")
            print(f"Directory exists: {os.path.exists(script_dir)}")
            raise e
        
        # 打印脚本内容用于调试
        print("Generated script content:")
        print(script_content)
        print("End of script content")
        
        # 保存脚本内容到一个临时文件，方便调试
        debug_script_path = os.path.join(script_dir, "debug_script.py")
        with open(debug_script_path, "w", encoding="utf-8") as f:
            f.write(script_content)
        print(f"Debug script saved to: {debug_script_path}")
        
        # 验证脚本文件是否存在
        if not os.path.exists(script_path):
            raise Exception(f"Script file not found at {script_path}")
        
        # 读取并打印实际保存的脚本内容
        try:
            with open(script_path, 'r') as f:
                saved_content = f.read()
            print("Saved script content:")
            print(saved_content)
            print("End of saved script content")
        except Exception as e:
            print(f"ERROR: Failed to read saved script: {str(e)}")
        
        # 运行脚本
        cmd = [
            "/home/yons/container2/sam-3d-object/miniconda3/envs/sam3d-objects/bin/python",
            script_path
        ]
        
        # 设置环境变量以跳过sam3d_objects初始化并添加Python路径
        env = os.environ.copy()
        env['LIDRA_SKIP_INIT'] = 'true'
        env['PYTHONPATH'] = f"{SAM3D_DIR}:{os.path.join(SAM3D_DIR, 'notebook')}:" + env.get('PYTHONPATH', '')
        # Use GPU 1 to avoid memory conflict with sam3_fastapi on GPU 0
        env['CUDA_VISIBLE_DEVICES'] = '1'
        
        print(f"Running command: {' '.join(cmd)}")
        print(f"Working directory: {script_dir}")
        print(f"Script file size: {os.path.getsize(script_path)} bytes")
        
        # 先尝试直接执行脚本文件
        import subprocess
        # 验证Python可执行文件存在
        python_exe = cmd[0]
        if not os.path.exists(python_exe):
            raise Exception(f"Python可执行文件不存在: {python_exe}")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=script_dir, env=env)
        except Exception as e:
            print(f"ERROR: Failed to run subprocess: {str(e)}")
            # 尝试直接执行Python代码并捕获输出
            import io
            import sys
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            captured_stdout = io.StringIO()
            captured_stderr = io.StringIO()
            sys.stdout = captured_stdout
            sys.stderr = captured_stderr
            try:
                # Create a clean execution environment
                exec_env = {
                    'os': __import__('os'),
                    'sys': __import__('sys'),
                    'traceback': __import__('traceback'),
                    'SAM3D_DIR': SAM3D_DIR,
                    'config_path': config_path,
                    'compile': compile,
                    'image_path': image_path,
                    'mask_path': mask_path,
                    'mask_index': mask_index,
                    'seed': seed,
                    'output_path': output_path
                }
                
                # Set environment variables
                os.environ['LIDRA_SKIP_INIT'] = 'true'
                
                # Execute the script content in the clean environment
                exec(script_content, exec_env)
                stdout_output = captured_stdout.getvalue()
                stderr_output = captured_stderr.getvalue()
                result = subprocess.CompletedProcess(cmd, 0, stdout=stdout_output, stderr=stderr_output)
            except Exception as e2:
                stdout_output = captured_stdout.getvalue()
                stderr_output = captured_stderr.getvalue() + "\n" + str(e2)
                result = subprocess.CompletedProcess(cmd, 1, stdout=stdout_output, stderr=stderr_output)
            finally:
                sys.stdout = old_stdout
                sys.stderr = old_stderr
            # Check if output file was created for exec case
            if result.returncode == 0 and not os.path.exists(output_path):
                print(f"ERROR: Output file not found at {output_path}")
                result = subprocess.CompletedProcess(cmd, 1, stdout=result.stdout, stderr=result.stderr + "\nERROR: Output file was not generated despite successful return code")
        
        # Check if output file was created
        if result.returncode == 0 and not os.path.exists(output_path):
            print(f"ERROR: Output file not found at {output_path}")
            result = subprocess.CompletedProcess(cmd, 1, stdout=result.stdout, stderr=result.stderr + "\nERROR: Output file was not generated despite successful return code")
        
        # 检查脚本文件是否存在
        if not os.path.exists(script_path):
            print(f"WARNING: Script file was deleted during execution: {script_path}")
        else:
            print(f"INFO: Script file still exists after execution: {script_path}")
        
        # 打印更详细的错误信息
        if result.returncode != 0:
            print(f"ERROR: Command failed with return code {result.returncode}")
            print(f"ERROR: Stderr: {result.stderr}")
            print(f"ERROR: Stdout: {result.stdout}")
        
        # 打印运行结果
        print(f"Command return code: {result.returncode}")
        print(f"Command stdout: {result.stdout}")
        print(f"Command stderr: {result.stderr}")
        
        # 不清理临时脚本，方便调试
        # if os.path.exists(script_path):
        #     os.remove(script_path)
        
        if result.returncode == 0:
            return {
                "success": True,
                "message": "单目标3D生成成功",
                "stdout": result.stdout,
                "stderr": result.stderr
            }
        else:
            return {
                "success": False,
                "message": "单目标3D生成失败",
                "stdout": result.stdout,
                "stderr": result.stderr
            }
            
    except Exception as e:
        return {
            "success": False,
            "message": f"单目标3D生成异常: {str(e)}",
            "stdout": "",
            "stderr": str(e)
        }

def run_batch_generation(input_dir: str, output_dir: str, config_path: str, 
                        seed: int = 42, compile: bool = False) -> Dict:
    """
    运行批量3D生成（基于batch_process.py）
    """
    try:
        # 构建命令
        batch_process_script = os.path.join(SAM3D_DIR, "batch_process.py")
        
        cmd = [
            "/home/yons/container2/sam-3d-object/miniconda3/envs/sam3d-objects/bin/python",
            batch_process_script,
            "-i", input_dir,
            "-o", output_dir,
            "--config_path", config_path,
            "--seed", str(seed)
        ]
        
        if compile:
            cmd.append("--compile")
        
        # 运行批处理
        # 设置环境变量以跳过sam3d_objects初始化并添加Python路径
        env = os.environ.copy()
        env['LIDRA_SKIP_INIT'] = 'true'
        env['PYTHONPATH'] = SAM3D_DIR + ':' + env.get('PYTHONPATH', '')
        # Use GPU 1 to avoid memory conflict with sam3_fastapi on GPU 0
        env['CUDA_VISIBLE_DEVICES'] = '1'
        
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=SAM3D_DIR, env=env)
        
        if result.returncode == 0:
            return {
                "success": True,
                "message": "批量3D生成成功",
                "stdout": result.stdout,
                "stderr": result.stderr
            }
        else:
            return {
                "success": False,
                "message": "批量3D生成失败",
                "stdout": result.stdout,
                "stderr": result.stderr
            }
            
    except Exception as e:
        return {
            "success": False,
            "message": f"批量3D生成异常: {str(e)}",
            "stdout": "",
            "stderr": str(e)
        }

# ============ 4. API端点 ============

@app.post("/generate/single", response_model=GenerationResponse)
async def generate_single_3d(
    image: UploadFile = File(..., description="输入图像"),
    mask: UploadFile = File(..., description="掩码图像"),
    output_name: str = Form("single_3d_model"),
    config_path: str = Form(CONFIG_PATH),
    seed: int = Form(42),
    compile: bool = Form(False)
):
    """
    单目标3D模型生成
    
    基于demo.py的功能，处理单个图像和掩码对，生成3D模型
    """
    start_time = datetime.now()
    task_id = str(uuid.uuid4())
    
    try:
        # 创建会话目录
        session_dir = create_working_session()
        
        # 保存上传的文件
        image_path = os.path.join(session_dir, "image.png")
        mask_path = os.path.join(session_dir, "0.png")  # 使用0.png作为掩码文件名
        output_path = os.path.join(session_dir, f"{output_name}.ply")
        
        # 保存图像
        image_content = await image.read()
        with open(image_path, "wb") as f:
            f.write(image_content)
        
        # 保存掩码
        mask_content = await mask.read()
        with open(mask_path, "wb") as f:
            f.write(mask_content)
        
        # 验证配置文件路径
        if not os.path.exists(config_path):
            raise HTTPException(400, f"配置文件不存在: {config_path}")
        
        # 运行单目标生成
        result = run_single_generation(
            image_path=image_path,
            mask_path=mask_path,
            output_path=output_path,
            config_path=config_path,
            seed=seed,
            compile=compile
        )
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        if result["success"]:
            return GenerationResponse(
                success=True,
                message=result["message"],
                output_path=output_path,
                processing_time=processing_time,
                task_id=task_id
            )
        else:
            return GenerationResponse(
                success=False,
                message=result["message"],
                error=result["stderr"],
                processing_time=processing_time,
                task_id=task_id
            )
            
    except Exception as e:
        processing_time = (datetime.now() - start_time).total_seconds()
        return GenerationResponse(
            success=False,
            message="单目标3D生成失败",
            error=str(e),
            processing_time=processing_time,
            task_id=task_id
        )

@app.post("/generate/batch", response_model=GenerationResponse)
async def generate_batch_3d(
    input_dir: str = Form(..., description="输入目录路径"),
    output_dir: str = Form(..., description="输出目录路径"),
    output_prefix: str = Form("batch_3d_model"),
    config_path: str = Form(CONFIG_PATH),
    seed: int = Form(42),
    compile: bool = Form(False)
):
    """
    批量3D模型生成
    
    基于batch_process.py的功能，处理目录中的多个图像和掩码对
    """
    start_time = datetime.now()
    task_id = str(uuid.uuid4())
    
    try:
        # 验证输入目录
        input_dir = get_absolute_path(input_dir)
        if not os.path.exists(input_dir):
            raise HTTPException(400, f"输入目录不存在: {input_dir}")
        
        # 创建输出目录
        output_dir = get_absolute_path(output_dir)
        os.makedirs(output_dir, exist_ok=True)
        
        # 验证配置文件路径
        if not os.path.exists(config_path):
            raise HTTPException(400, f"配置文件不存在: {config_path}")
        
        # 运行批量生成
        result = run_batch_generation(
            input_dir=input_dir,
            output_dir=output_dir,
            config_path=config_path,
            seed=seed,
            compile=compile
        )
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        if result["success"]:
            return GenerationResponse(
                success=True,
                message=result["message"],
                output_path=output_dir,
                processing_time=processing_time,
                task_id=task_id
            )
        else:
            return GenerationResponse(
                success=False,
                message=result["message"],
                error=result["stderr"],
                processing_time=processing_time,
                task_id=task_id
            )
            
    except Exception as e:
        processing_time = (datetime.now() - start_time).total_seconds()
        return GenerationResponse(
            success=False,
            message="批量3D生成失败",
            error=str(e),
            processing_time=processing_time,
            task_id=task_id
        )

@app.post("/generate/auto")
async def auto_generate_3d(
    image: UploadFile = File(..., description="输入图像"),
    masks: List[UploadFile] = File(..., description="掩码图像列表"),
    output_name: str = Form("auto_3d_model"),
    output_path: str = Form(None),
    config_path: str = Form(CONFIG_PATH),
    seed: int = Form(42),
    compile: bool = Form(False)
):
    """
    自动模式3D模型生成
    
    根据掩码数量自动选择单目标或批量处理模式
    """
    start_time = datetime.now()
    task_id = str(uuid.uuid4())
    
    try:
        # 创建会话目录
        session_dir = create_working_session()
        
        # 保存上传的文件
        image_path = os.path.join(session_dir, "image.png")
        
        # 保存图像
        image_content = await image.read()
        with open(image_path, "wb") as f:
            f.write(image_content)
        
        # 保存掩码
        mask_count = len(masks)
        mask_dir = os.path.join(session_dir, "masks")
        os.makedirs(mask_dir, exist_ok=True)
        
        for i, mask_file in enumerate(masks):
            mask_path = os.path.join(mask_dir, f"{i}.png")
            mask_content = await mask_file.read()
            with open(mask_path, "wb") as f:
                f.write(mask_content)
        
        # 根据掩码数量选择处理模式
        if mask_count == 1:
            # 单目标模式
            if output_path is None:
                output_path = os.path.join(session_dir, f"{output_name}.ply")
            result = run_single_generation(
                image_path=image_path,
                mask_path=os.path.join(mask_dir, "0.png"),
                output_path=output_path,
                config_path=config_path,
                seed=seed,
                compile=compile
            )
        else:
            # 批量模式
            output_dir = os.path.join(session_dir, "output")
            result = run_batch_generation(
                input_dir=session_dir,
                output_dir=output_dir,
                config_path=config_path,
                seed=seed,
                compile=compile
            )
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return JSONResponse({
            "success": result["success"],
            "message": result["message"],
            "mode": "single" if mask_count == 1 else "batch",
            "mask_count": mask_count,
            "output_path": output_path if mask_count == 1 else output_dir,
            "processing_time": processing_time,
            "task_id": task_id,
            "stdout": result["stdout"],
            "stderr": result["stderr"]
        })
        
    except Exception as e:
        processing_time = (datetime.now() - start_time).total_seconds()
        return JSONResponse({
            "success": False,
            "message": "自动模式3D生成失败",
            "error": str(e),
            "processing_time": processing_time,
            "task_id": task_id
        }, status_code=500)

@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    }

@app.get("/config")
async def get_config():
    """获取配置信息"""
    return {
        "base_directory": BASE_DIR,
        "sam3d_directory": SAM3D_DIR,
        "config_path": CONFIG_PATH,
        "working_directory": WORKING_DIR,
        "config_exists": os.path.exists(CONFIG_PATH),
        "sam3d_exists": os.path.exists(SAM3D_DIR)
    }



# ============ 5. 启动应用 ============

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8005)