#!/usr/bin/env python3
"""独立点云查看器 —— 只用 gradio 的 Model3D 组件,不依赖 VGGT demo。

Model3D 是完全独立的 Gradio 组件,可以直接拿来渲染 GLB:
    import gradio as gr
    gr.Model3D(value="/abs/path/scene.glb", display_mode="point_cloud")

这个脚本额外做两件事:
  1. 吃 .ply 点云 / COLMAP sparse model,自动转成 GLB(trimesh)
  2. COLMAP 模型可以顺便把相机视锥也画出来,并且用和 VGGT demo 完全一样的
     坐标对齐方式(相机 0 移到原点 + YZ 翻转),方便和 demo 的 GLB 对照

用法:
    python glb_viewer.py scene.glb                          # 看 GLB
    python glb_viewer.py points3D.ply --display-mode point_cloud
    python glb_viewer.py /path/to/sparse/0 --show-cameras   # 看 COLMAP 模型
    python glb_viewer.py a.glb b.ply --port 8009
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colmap_read  # noqa: E402


def _opengl_flip():
    m = np.identity(4)
    m[1, 1] = -1
    m[2, 2] = -1
    return m


def colmap_model_to_glb(model_dir, out_glb, show_cameras=True, align="first_camera"):
    """把 COLMAP sparse model 转成 GLB(点云 + 可选相机视锥)。"""
    import trimesh

    cameras, images, points3D = colmap_read.read_colmap_model(model_dir)
    if not points3D:
        raise RuntimeError(f"{model_dir} 里没有 points3D")

    ids = sorted(points3D)
    verts = np.stack([points3D[i].xyz for i in ids])
    cols = np.stack([points3D[i].rgb for i in ids]).astype(np.uint8)

    scene = trimesh.Scene()
    scene.add_geometry(trimesh.PointCloud(vertices=verts, colors=cols))

    if show_cameras:
        try:
            from matplotlib import colormaps

            cmap = colormaps.get_cmap("gist_rainbow")
        except Exception:
            cmap = None
        lower = np.percentile(verts, 5, axis=0)
        upper = np.percentile(verts, 95, axis=0)
        scale = float(np.linalg.norm(upper - lower)) or 1.0
        for k, image_id in enumerate(sorted(images)):
            im = images[image_id]
            R_w2c = colmap_read.qvec2rotmat(im.qvec)
            c2w = np.identity(4)
            c2w[:3, :3] = R_w2c.T
            c2w[:3, 3] = -R_w2c.T @ im.tvec
            if cmap is not None:
                rgba = cmap(k / max(len(images), 1))
                color = tuple(int(255 * x) for x in rgba[:3])
            else:
                color = (200, 200, 200)
            _add_camera_cone(scene, c2w, color, scale)

    if align == "first_camera":
        first = images[sorted(images)[0]]
        w2c0 = np.identity(4)
        w2c0[:3, :3] = colmap_read.qvec2rotmat(first.qvec)
        w2c0[:3, 3] = first.tvec
        scene.apply_transform(np.linalg.inv(w2c0) @ _opengl_flip())

    scene.export(file_obj=out_glb)
    return out_glb


def _add_camera_cone(scene, c2w, color, scene_scale):
    """加一个视锥 mesh(和 VGGT demo 的相机表示类似)。"""
    import trimesh

    cam_width = scene_scale * 0.05
    cam_height = cam_width * 0.6
    depth = scene_scale * 0.15
    cone = trimesh.creation.cone(cam_width, cam_height, sections=4)
    cone.vertices = cone.vertices * np.array([depth / cam_height, 1.0, depth / cam_height])
    # 锥尖朝 -z(相机前方),再搬到原点
    cone.apply_translation([0, 0, depth / 2])

    mesh = trimesh.Trimesh(vertices=cone.vertices, faces=cone.faces)
    mesh.visual.face_colors = np.tile(
        np.array([color[0], color[1], color[2], 255], dtype=np.uint8), (len(mesh.faces), 1)
    )
    mesh.apply_transform(c2w)
    scene.add_geometry(mesh)


def ply_to_glb(path, out_glb):
    import trimesh

    obj = trimesh.load(path, process=False)
    scene = trimesh.Scene(obj if isinstance(obj, trimesh.Scene) else obj)
    scene.export(file_obj=out_glb)
    return out_glb


def main():
    ap = argparse.ArgumentParser(description="独立的 Model3D 点云/模型查看器")
    ap.add_argument("inputs", nargs="+", help="GLB / PLY / COLMAP sparse 目录")
    ap.add_argument("--port", type=int, default=8009)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument(
        "--display-mode",
        choices=["point_cloud", "solid", "wireframe"],
        default="point_cloud",
        help="Model3D 的渲染模式(点云用 point_cloud)",
    )
    ap.add_argument("--show-cameras", action="store_true", help="COLMAP 模型画出相机视锥")
    ap.add_argument(
        "--align",
        choices=["first_camera", "none"],
        default="first_camera",
        help="COLMAP 模型的对齐方式:first_camera = 相机0移到原点 + YZ翻转(和 VGGT demo 一致)",
    )
    ap.add_argument("--height", type=int, default=780)
    ap.add_argument("--tmp-dir", default="/tmp/glb_viewer", help="转换中间文件放哪")
    args = ap.parse_args()

    import gradio as gr

    os.makedirs(args.tmp_dir, exist_ok=True)
    entries = []
    for i, path in enumerate(args.inputs):
        path = os.path.abspath(path)
        if os.path.isdir(path):
            glb = os.path.join(args.tmp_dir, f"model_{i}.glb")
            colmap_model_to_glb(
                path, glb, show_cameras=args.show_cameras, align=args.align
            )
            entries.append((f"{os.path.basename(path)} (COLMAP)", glb))
        elif path.lower().endswith(".glb") or path.lower().endswith(".gltf"):
            entries.append((os.path.basename(path), path))
        elif path.lower().endswith(".ply"):
            glb = os.path.join(args.tmp_dir, f"cloud_{i}.glb")
            ply_to_glb(path, glb)
            entries.append((os.path.basename(path), glb))
        else:
            raise ValueError(f"不认识的输入: {path}")

    with gr.Blocks(title="点云查看器") as demo:
        for label, glb in entries:
            with gr.Tab(label):
                gr.Model3D(
                    value=glb,
                    height=args.height,
                    display_mode=args.display_mode,
                    zoom_speed=0.2,
                    pan_speed=0.2,
                    label=label,
                )

    # Model3D 的文件要能被浏览器拿到,不在工作目录下的要显式允许
    allowed = [d for d in {os.path.dirname(g) for _, g in entries} if d]
    print(f"[+] 打开 http://127.0.0.1:{args.port}")
    demo.launch(server_name=args.host, server_port=args.port, allowed_paths=allowed)


if __name__ == "__main__":
    main()
