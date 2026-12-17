from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import os
import uuid
import shutil
import subprocess
import logging
from typing import List, Optional

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Gaussian Model Cleaning API")

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 配置临时目录
TEMP_DIR = "/tmp/gsclean_uploads"
os.makedirs(TEMP_DIR, exist_ok=True)

# 后台任务函数：清理临时目录
def cleanup_temp_dir(temp_dir: str):
    """清理临时目录"""
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
        logger.info(f"清理临时目录: {temp_dir}")

@app.post("/api/clean_gaussian")
async def clean_gaussian(
    background_tasks: BackgroundTasks,
    mask_files: List[UploadFile] = File(...),
    ply_file: UploadFile = File(...),
    cameras_json: UploadFile = File(...),
    threshold: Optional[int] = Form(127),
    invert: Optional[bool] = Form(False),
    workers: Optional[int] = Form(8),
    clean_gs_threshold: Optional[float] = Form(0.5),
    eps: Optional[float] = Form(0.2),
    min_points: Optional[int] = Form(20),
    top_k: Optional[int] = Form(1)):
    """
    高斯模型清理API端点
    
    参数:
    mask_files: 上传的mask文件列表
    ply_file: 上传的高斯模型ply文件
    cameras_json: 上传的cameras.json文件
    threshold: 二值化阈值，默认127
    invert: 是否反转mask颜色，默认False
    workers: 并行处理的进程数，默认8
    clean_gs_threshold: 首次分割阈值，默认0.5
    eps: DBSCAN聚类半径，默认0.2
    min_points: DBSCAN最小点数，默认20
    top_k: 保留最大的k个簇，默认1
    """
    try:
        # 创建临时目录
        task_id = str(uuid.uuid4())
        temp_dir = os.path.join(TEMP_DIR, task_id)
        os.makedirs(temp_dir, exist_ok=True)
        
        # 创建子目录
        mask_input_dir = os.path.join(temp_dir, "mask_input")
        os.makedirs(mask_input_dir, exist_ok=True)
        
        # 保存上传的文件
        # 保存mask文件
        for mask_file in mask_files:
            mask_path = os.path.join(mask_input_dir, mask_file.filename)
            with open(mask_path, "wb") as buffer:
                shutil.copyfileobj(mask_file.file, buffer)
        
        # 保存ply文件
        ply_path = os.path.join(temp_dir, ply_file.filename)
        with open(ply_path, "wb") as buffer:
            shutil.copyfileobj(ply_file.file, buffer)
        
        # 保存cameras_json文件
        cameras_path = os.path.join(temp_dir, cameras_json.filename)
        with open(cameras_path, "wb") as buffer:
            shutil.copyfileobj(cameras_json.file, buffer)
        
        # 执行清理流程
        output_dir = os.path.join(temp_dir, "output")
        os.makedirs(output_dir, exist_ok=True)
        
        # 调用run_cleaning.py脚本
        cmd = [
            "python", "run_cleaning.py",
            "--mask_input", mask_input_dir,
            "--ply_file", ply_path,
            "--cameras_json", cameras_path,
            "--output_dir", output_dir,
            "--threshold", str(threshold),
            "--workers", str(workers),
            "--clean_gs_threshold", str(clean_gs_threshold),
            "--eps", str(eps),
            "--min_points", str(min_points),
            "--top_k", str(top_k)
        ]
        
        if invert:
            cmd.append("--invert")
        
        logger.info(f"执行清理命令: {' '.join(cmd)}")
        
        # 执行命令
        result = subprocess.run(cmd, capture_output=True, text=True, cwd="/app")
        
        logger.info(f"清理命令 stdout: {result.stdout}")
        logger.info(f"清理命令 stderr: {result.stderr}")
        logger.info(f"清理命令 返回码: {result.returncode}")
        
        # 检查执行结果
        if result.returncode != 0:
            raise Exception(f"清理流程执行失败: {result.stderr}")
        
        # 验证处理结果文件存在
        temp_final_ply = os.path.join(output_dir, "final_cleaned.ply")
        if not os.path.exists(temp_final_ply):
            raise Exception("处理结果文件不存在")
        
        # 将处理结果复制到DataStation目录
        final_filename = f"final_cleaned_{task_id}.ply"
        final_cleaned_ply = os.path.join("/home/yons/container2/DataStation", final_filename)
        shutil.copy2(temp_final_ply, final_cleaned_ply)
        
        # 添加后台任务：清理临时目录
        background_tasks.add_task(cleanup_temp_dir, temp_dir)
        
        return FileResponse(
            path=final_cleaned_ply,
            filename="final_cleaned.ply",
            media_type="application/octet-stream"
        )
        
    except Exception as e:
        # 出错时清理临时目录
        if 'temp_dir' in locals():
            cleanup_temp_dir(temp_dir)
        logger.error(f"API服务出错: {str(e)}")
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")

@app.get("/api/health")
async def health_check():
    return {"status": "ok", "message": "GSClean API is running"}
