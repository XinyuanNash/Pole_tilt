"""tilt_api —— 杆塔倾斜角自动化 API。

一条管线跑完四步,输出倾斜角:

    ① SAM3 词表分割   → pole/ 与 ground/ 两套掩码 + 规范化图片副本
    ② VGGT 推理       → predictions.npz(深度 + 位姿)
    ③ run_cleaning_points ×2 → pole/ground 两个干净点云
    ④ fit_line --ground_ply → 用地面平面法向当「上方向」算倾斜角

对外是 FastAPI 服务(同步 + 异步 job 两种形态),也带一个走同一条管线的 CLI。
"""

from .pipeline import PipelineError, TiltParams, run_pipeline

__all__ = ["PipelineError", "TiltParams", "run_pipeline"]
