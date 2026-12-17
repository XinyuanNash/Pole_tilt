#!/usr/bin/env python3
"""
图片格式转换命令行工具
支持单图或文件夹批量转换，可选递归、质量、尺寸等参数
依赖: pip install pillow
"""

import argparse
import sys
from pathlib import Path
from PIL import Image, ImageOps

# 支持的输入格式（Pillow可读取的常见格式）
SUPPORTED_INPUT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}
# 支持的输出格式（Pillow可写入的常见格式）
SUPPORTED_OUTPUT = {"jpg", "jpeg", "png", "bmp", "tiff", "gif", "webp"}


def collect_images(input_path: Path, recursive: bool = False):
    """收集需要转换的图片路径"""
    files = []
    pattern = "**/*" if recursive else "*"
    for p in input_path.glob(pattern):
        if p.is_file() and p.suffix.lower() in SUPPORTED_INPUT:
            files.append(p)
    return sorted(files)


def convert_image(in_path: Path, out_path: Path, fmt: str, quality: int = 95, size: tuple = None):
    """转换单张图片"""
    try:
        with Image.open(in_path) as im:
            # 处理透明通道：JPEG/WEBP不支持透明；GIF保存为P模式时避免调色板问题
            if fmt.lower() in ("jpg", "jpeg") and im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGB")
            elif fmt.lower() == "gif":
                # 若源为P模式且有透明，先转RGBA再保存为GIF（调色板模式易丢失透明）
                if im.mode == "P" and "transparency" in im.info:
                    im = im.convert("RGBA")
                # 可选：统一转P模式以减小体积（会丢失Alpha）
                # im = im.convert("P", palette=Image.ADAPTIVE)

            # 等比缩放（保持宽高比）
            if size:
                im = ImageOps.contain(im, size, method=Image.LANCZOS)

            # 选择 Pillow 的标准格式名
            fmt_pillow = "JPEG" if fmt.lower() in ("jpg", "jpeg") else fmt.upper()
            save_kwargs = {"format": fmt_pillow}
            if fmt_pillow in ("JPEG", "WEBP"):
                save_kwargs["quality"] = quality
                if fmt_pillow == "JPEG":
                    save_kwargs["optimize"] = True
            im.save(out_path, **save_kwargs)
        return True
    except Exception as e:
        print(f"[ERROR] 转换失败: {in_path} -> {out_path} : {e}", file=sys.stderr)
        return False


def main():
    parser = argparse.ArgumentParser(description="图片格式转换工具（单图或文件夹批量）")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("-i", "--input", type=Path, help="输入图片路径")
    group.add_argument("-d", "--directory", type=Path, help="输入文件夹路径")
    parser.add_argument("-o", "--output", type=Path, required=True, help="输出图片或文件夹路径")
    parser.add_argument("-t", "--type", required=True, choices=SUPPORTED_OUTPUT, help="目标格式: jpg/jpeg/png/bmp/tiff/gif/webp")
    parser.add_argument("-q", "--quality", type=int, default=95, choices=range(1, 101), metavar="[1-100]",
                        help="质量 1-100（JPG/WEBP有效）")
    parser.add_argument("-W", "--width", type=int, help="输出宽度（像素）")
    parser.add_argument("--height", type=int, help="输出高度（像素）")
    parser.add_argument("-H", "--height-short", type=int, help=argparse.SUPPRESS)  # 兼容短选项，不对外显示
    parser.add_argument("-r", "--recursive", action="store_true", help="递归处理子目录")
    args = parser.parse_args()

    # 兼容：如果提供了 -H，则覆盖 --height
    if args.height_short is not None:
        args.height = args.height_short

    # 校验输入
    if args.input and not args.input.exists():
        print(f"[ERROR] 输入文件不存在: {args.input}", file=sys.stderr)
        sys.exit(1)
    if args.directory and not args.directory.exists():
        print(f"[ERROR] 输入目录不存在: {args.directory}", file=sys.stderr)
        sys.exit(1)

    # 准备尺寸（保持宽高比）
    size = None
    if args.width or args.height:
        # 使用一个足够大的数，确保保持宽高比
        size = (args.width or 99999, args.height or 99999)

    # 单图模式
    if args.input:
        if args.input.suffix.lower() not in SUPPORTED_INPUT:
            print(f"[ERROR] 不支持的输入格式: {args.input.suffix}", file=sys.stderr)
            sys.exit(1)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if convert_image(args.input, args.output, args.type, args.quality, size):
            print(f"[OK] 已保存: {args.output}")
        else:
            sys.exit(1)
        return

    # 文件夹模式
    if args.directory:
        files = collect_images(args.directory, args.recursive)
        if not files:
            print("[WARN] 未找到可处理的图片文件。", file=sys.stderr)
            return
        # 若输出为已存在文件，则仅处理该单文件
        if args.output.exists() and args.output.is_file():
            if len(files) != 1:
                print("[ERROR] 输出为文件时，输入目录应仅包含一张图片。", file=sys.stderr)
                sys.exit(1)
            if convert_image(files[0], args.output, args.type, args.quality, size):
                print(f"[OK] 已保存: {args.output}")
            else:
                sys.exit(1)
            return

        # 输出为目录：批量转换
        args.output.mkdir(parents=True, exist_ok=True)
        success = 0
        fail = 0
        for f in files:
            rel = f.relative_to(args.directory)
            out_file = args.output / rel.with_suffix(f".{args.type.lower()}")
            out_file.parent.mkdir(parents=True, exist_ok=True)
            # 跳过同格式
            if f.suffix.lower() == f".{args.type.lower()}":
                print(f"[SKIP] 跳过同格式: {f}")
                continue
            if convert_image(f, out_file, args.type, args.quality, size):
                print(f"[OK] 已保存: {out_file}")
                success += 1
            else:
                fail += 1
        print(f"[DONE] 成功: {success}, 失败: {fail}")


if __name__ == "__main__":
    main()