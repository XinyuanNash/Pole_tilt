import cv2
import os
import numpy as np
import argparse
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

def process_single_image(args):
    img_path, output_path, threshold, invert = args
    
    # 1. 读取图像 (灰度模式)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return f"Error: Could not read {img_path}"

    # 2. 二值化处理
    # threshold 默认 127，将图像转为只有 0 和 255
    _, binary = cv2.threshold(img, threshold, 255, cv2.THRESH_BINARY)

    # 3. 如果需要反转（即原来白色的变背景，黑色的变物体）
    if invert:
        binary = cv2.bitwise_not(binary)

    # 4. 保存
    cv2.imwrite(output_path, binary)
    return None

def main():
    parser = argparse.ArgumentParser(description="批量转换 Mask 为 0/255 二值图")
    parser.add_argument("-i", "--input", type=str, required=True, help="输入 Mask 文件夹路径")
    parser.add_argument("-o", "--output", type=str, required=True, help="输出文件夹路径")
    parser.add_argument("-t", "--threshold", type=int, default=127, help="二值化阈值 (0-255), 默认 127")
    parser.add_argument("--invert", action="store_true", help="是否反转颜色 (黑白互换)")
    parser.add_argument("-w", "--workers", type=int, default=4, help="线程数/进程数")

    args = parser.parse_args()

    if not os.path.exists(args.output):
        os.makedirs(args.output)

    # 获取所有图片文件
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.pgm')
    image_files = [f for f in os.listdir(args.input) if f.lower().endswith(valid_extensions)]
    
    tasks = []
    for f in image_files:
        tasks.append((
            os.path.join(args.input, f),
            os.path.join(args.output, f),
            args.threshold,
            args.invert
        ))

    print(f"开始处理 {len(tasks)} 张图片...")

    # 使用多进程加速转换
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        results = list(tqdm(executor.map(process_single_image, tasks), total=len(tasks)))

    # 错误检查
    errors = [e for e in results if e is not None]
    if errors:
        print(f"\n处理过程中出现 {len(errors)} 个错误:")
        for e in errors[:5]: print(e)
    else:
        print("\n[Done] 所有图片已成功转换并存至: " + args.output)

if __name__ == "__main__":
    main()
