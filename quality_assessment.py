"""
图像质量评估模块
Image Quality Assessment Module for Satellite Rendering

提供专业的图像质量指标计算：
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)
- SNR (Signal-to-Noise Ratio)
- 噪声水平分析
- 对比度分析

作者: 卫星渲染系统
版本: 2.0
"""

import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import json


def calculate_psnr(img1: np.ndarray, img2: np.ndarray, max_value: float = 255.0) -> float:
    """
    计算峰值信噪比 (PSNR)

    Args:
        img1: 参考图像（numpy array）
        img2: 测试图像（numpy array）
        max_value: 像素最大值，默认255（8-bit图像）

    Returns:
        PSNR值（dB），越高越好，通常 > 30dB 为良好
    """
    if img1.shape != img2.shape:
        raise ValueError(f"图像尺寸不匹配: {img1.shape} vs {img2.shape}")

    # 计算均方误差 (MSE)
    mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)

    if mse == 0:
        return float('inf')  # 完全相同

    # PSNR = 10 * log10(MAX² / MSE)
    psnr = 10 * np.log10((max_value ** 2) / mse)
    return float(psnr)


def calculate_ssim(img1: np.ndarray, img2: np.ndarray, max_value: float = 255.0) -> float:
    """
    计算结构相似性指数 (SSIM)
    简化版本，适用于单通道图像

    Args:
        img1: 参考图像
        img2: 测试图像
        max_value: 像素最大值

    Returns:
        SSIM值（0-1），越接近1越好
    """
    if img1.shape != img2.shape:
        raise ValueError(f"图像尺寸不匹配: {img1.shape} vs {img2.shape}")

    # 转换为float
    img1 = img1.astype(float)
    img2 = img2.astype(float)

    # 常数（避免除零）
    C1 = (0.01 * max_value) ** 2
    C2 = (0.03 * max_value) ** 2

    # 计算均值
    mu1 = np.mean(img1)
    mu2 = np.mean(img2)

    # 计算方差和协方差
    sigma1_sq = np.var(img1)
    sigma2_sq = np.var(img2)
    sigma12 = np.mean((img1 - mu1) * (img2 - mu2))

    # SSIM公式
    numerator = (2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2)

    ssim = numerator / denominator
    return float(ssim)


def calculate_snr(img: np.ndarray, signal_region: Optional[np.ndarray] = None,
                  noise_region: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    计算信噪比 (SNR)

    Args:
        img: 输入图像
        signal_region: 信号区域掩码（可选）
        noise_region: 噪声区域掩码（可选）

    Returns:
        字典包含 SNR（dB）、信号均值、噪声标准差
    """
    img = img.astype(float)

    if signal_region is not None:
        signal = img[signal_region > 0]
    else:
        # 假设图像中心区域为信号
        h, w = img.shape[:2]
        signal = img[h//4:3*h//4, w//4:3*w//4]

    if noise_region is not None:
        noise = img[noise_region > 0]
    else:
        # 假设图像边缘区域为噪声
        h, w = img.shape[:2]
        noise = np.concatenate([
            img[:h//8, :].flatten(),
            img[-h//8:, :].flatten(),
            img[:, :w//8].flatten(),
            img[:, -w//8:].flatten()
        ])

    signal_mean = np.mean(signal)
    noise_std = np.std(noise)

    if noise_std == 0:
        snr_db = float('inf')
    else:
        snr = signal_mean / noise_std
        snr_db = 20 * np.log10(snr)

    return {
        'snr_db': float(snr_db),
        'signal_mean': float(signal_mean),
        'noise_std': float(noise_std)
    }


def analyze_noise_level(img: np.ndarray) -> Dict[str, float]:
    """
    分析图像噪声水平
    使用多种指标评估噪声

    Args:
        img: 输入图像（灰度或彩色）

    Returns:
        噪声分析结果字典
    """
    img = img.astype(float)

    # 如果是彩色图像，转换为灰度
    if len(img.shape) == 3:
        # 使用标准权重转换为灰度
        img_gray = 0.2989 * img[:,:,0] + 0.5870 * img[:,:,1] + 0.1140 * img[:,:,2]
    else:
        img_gray = img

    # 方法1: 拉普拉斯方差法（估计噪声）
    # 使用拉普拉斯算子检测高频噪声
    laplacian = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])

    # 手动卷积（避免依赖scipy）
    h, w = img_gray.shape
    filtered = np.zeros_like(img_gray)
    for i in range(1, h-1):
        for j in range(1, w-1):
            filtered[i, j] = np.sum(img_gray[i-1:i+2, j-1:j+2] * laplacian)

    noise_var_laplacian = np.var(filtered)

    # 方法2: 局部标准差法
    # 计算小块区域的标准差，评估局部噪声
    block_size = 8
    local_stds = []
    for i in range(0, h - block_size, block_size):
        for j in range(0, w - block_size, block_size):
            block = img_gray[i:i+block_size, j:j+block_size]
            local_stds.append(np.std(block))

    noise_std_local = np.median(local_stds)  # 使用中位数避免异常值

    # 方法3: 高通滤波法
    # 简单的高通滤波（差分）
    diff_h = np.diff(img_gray, axis=0)
    diff_v = np.diff(img_gray, axis=1)
    noise_std_highpass = np.sqrt(np.var(diff_h) + np.var(diff_v))

    return {
        'laplacian_variance': float(noise_var_laplacian),
        'local_std_median': float(noise_std_local),
        'highpass_std': float(noise_std_highpass),
        'estimated_noise_level': float(noise_std_local),  # 推荐值
    }


def analyze_contrast(img: np.ndarray) -> Dict[str, float]:
    """
    分析图像对比度

    Args:
        img: 输入图像

    Returns:
        对比度分析结果
    """
    img = img.astype(float)

    # 如果是彩色图像，转换为灰度
    if len(img.shape) == 3:
        img_gray = 0.2989 * img[:,:,0] + 0.5870 * img[:,:,1] + 0.1140 * img[:,:,2]
    else:
        img_gray = img

    # 方法1: RMS对比度
    rms_contrast = np.std(img_gray) / np.mean(img_gray) if np.mean(img_gray) > 0 else 0

    # 方法2: Michelson对比度
    i_max = np.max(img_gray)
    i_min = np.min(img_gray)
    if i_max + i_min > 0:
        michelson_contrast = (i_max - i_min) / (i_max + i_min)
    else:
        michelson_contrast = 0

    # 方法3: Weber对比度（局部）
    # 计算与局部背景的对比
    mean_intensity = np.mean(img_gray)
    weber_contrast = np.std(img_gray) / mean_intensity if mean_intensity > 0 else 0

    # 动态范围
    dynamic_range = i_max - i_min

    return {
        'rms_contrast': float(rms_contrast),
        'michelson_contrast': float(michelson_contrast),
        'weber_contrast': float(weber_contrast),
        'dynamic_range': float(dynamic_range),
        'min_intensity': float(i_min),
        'max_intensity': float(i_max),
        'mean_intensity': float(mean_intensity),
    }


def generate_quality_report(
    img: np.ndarray,
    reference_img: Optional[np.ndarray] = None,
    img_name: str = "image"
) -> Dict:
    """
    生成完整的图像质量报告

    Args:
        img: 待评估的图像
        reference_img: 参考图像（可选，用于PSNR/SSIM计算）
        img_name: 图像名称

    Returns:
        完整的质量报告字典
    """
    report = {
        'image_name': img_name,
        'image_shape': img.shape,
        'dtype': str(img.dtype),
    }

    # 基础统计
    report['statistics'] = {
        'min': float(np.min(img)),
        'max': float(np.max(img)),
        'mean': float(np.mean(img)),
        'std': float(np.std(img)),
    }

    # 噪声分析
    report['noise_analysis'] = analyze_noise_level(img)

    # 对比度分析
    report['contrast_analysis'] = analyze_contrast(img)

    # 如果有参考图像，计算PSNR和SSIM
    if reference_img is not None:
        try:
            # 确保图像尺寸匹配
            if img.shape == reference_img.shape:
                # 转换为灰度（如果是彩色）
                if len(img.shape) == 3:
                    img_gray = 0.2989 * img[:,:,0] + 0.5870 * img[:,:,1] + 0.1140 * img[:,:,2]
                    ref_gray = 0.2989 * reference_img[:,:,0] + 0.5870 * reference_img[:,:,1] + 0.1140 * reference_img[:,:,2]
                else:
                    img_gray = img
                    ref_gray = reference_img

                psnr = calculate_psnr(ref_gray, img_gray)
                ssim = calculate_ssim(ref_gray, img_gray)

                report['comparison'] = {
                    'psnr_db': float(psnr),
                    'ssim': float(ssim),
                    'reference_provided': True
                }
            else:
                report['comparison'] = {
                    'error': 'Image size mismatch',
                    'reference_provided': False
                }
        except Exception as e:
            report['comparison'] = {
                'error': str(e),
                'reference_provided': False
            }

    # SNR分析
    try:
        snr_result = calculate_snr(img)
        report['snr_analysis'] = snr_result
    except Exception as e:
        report['snr_analysis'] = {'error': str(e)}

    return report


def format_quality_report_text(report: Dict) -> str:
    """
    将质量报告格式化为可读文本

    Args:
        report: generate_quality_report() 返回的报告字典

    Returns:
        格式化的文本报告
    """
    text = f"""
╔══════════════════════════════════════════════════════════════╗
║          图像质量评估报告 (Image Quality Report)            ║
╚══════════════════════════════════════════════════════════════╝

【图像信息】
  • 名称: {report['image_name']}
  • 尺寸: {report['image_shape']}
  • 类型: {report['dtype']}

【基础统计】
  • 最小值: {report['statistics']['min']:.2f}
  • 最大值: {report['statistics']['max']:.2f}
  • 均值: {report['statistics']['mean']:.2f}
  • 标准差: {report['statistics']['std']:.2f}

【噪声分析】
  • 估计噪声水平: {report['noise_analysis']['estimated_noise_level']:.4f}
  • 拉普拉斯方差: {report['noise_analysis']['laplacian_variance']:.4f}
  • 局部标准差中位数: {report['noise_analysis']['local_std_median']:.4f}
  • 高通滤波标准差: {report['noise_analysis']['highpass_std']:.4f}

【对比度分析】
  • RMS对比度: {report['contrast_analysis']['rms_contrast']:.4f}
  • Michelson对比度: {report['contrast_analysis']['michelson_contrast']:.4f}
  • Weber对比度: {report['contrast_analysis']['weber_contrast']:.4f}
  • 动态范围: {report['contrast_analysis']['dynamic_range']:.2f}

【信噪比 (SNR)】
"""

    if 'error' in report.get('snr_analysis', {}):
        text += f"  • 错误: {report['snr_analysis']['error']}\n"
    else:
        text += f"  • SNR: {report['snr_analysis']['snr_db']:.2f} dB\n"
        text += f"  • 信号均值: {report['snr_analysis']['signal_mean']:.2f}\n"
        text += f"  • 噪声标准差: {report['snr_analysis']['noise_std']:.4f}\n"

    if 'comparison' in report:
        text += "\n【与参考图像对比】\n"
        if report['comparison'].get('reference_provided', False):
            text += f"  • PSNR: {report['comparison']['psnr_db']:.2f} dB"
            if report['comparison']['psnr_db'] > 40:
                text += " (优秀)\n"
            elif report['comparison']['psnr_db'] > 30:
                text += " (良好)\n"
            else:
                text += " (一般)\n"

            text += f"  • SSIM: {report['comparison']['ssim']:.4f}"
            if report['comparison']['ssim'] > 0.95:
                text += " (优秀)\n"
            elif report['comparison']['ssim'] > 0.90:
                text += " (良好)\n"
            else:
                text += " (一般)\n"
        else:
            text += f"  • 错误: {report['comparison'].get('error', '未提供参考图像')}\n"

    text += "\n════════════════════════════════════════════════════════════════\n"

    return text


def batch_analyze_renders(
    image_dir: Path,
    reference_dir: Optional[Path] = None,
    output_json: Optional[Path] = None
) -> List[Dict]:
    """
    批量分析渲染图像

    Args:
        image_dir: 图像目录
        reference_dir: 参考图像目录（可选）
        output_json: 输出JSON报告路径（可选）

    Returns:
        报告列表
    """
    try:
        from PIL import Image
    except ImportError:
        print("警告: 需要安装 Pillow 库 (pip install Pillow)")
        return []

    image_dir = Path(image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"图像目录不存在: {image_dir}")

    reports = []

    # 支持的图像格式
    image_extensions = ['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.exr']

    for img_path in image_dir.iterdir():
        if img_path.suffix.lower() not in image_extensions:
            continue

        # 读取图像
        try:
            img = np.array(Image.open(img_path))
        except Exception as e:
            print(f"警告: 无法读取图像 {img_path}: {e}")
            continue

        # 查找对应的参考图像
        reference_img = None
        if reference_dir:
            ref_path = reference_dir / img_path.name
            if ref_path.exists():
                try:
                    reference_img = np.array(Image.open(ref_path))
                except Exception as e:
                    print(f"警告: 无法读取参考图像 {ref_path}: {e}")

        # 生成报告
        report = generate_quality_report(img, reference_img, img_path.name)
        reports.append(report)

        print(f"已分析: {img_path.name}")

    # 保存JSON报告
    if output_json:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(reports, f, indent=2, ensure_ascii=False)
        print(f"已保存报告: {output_json}")

    return reports


if __name__ == '__main__':
    # 测试代码
    print("="*70)
    print("图像质量评估模块测试")
    print("="*70)

    # 生成测试图像
    np.random.seed(42)
    test_img = np.random.rand(512, 512) * 255
    test_img_noisy = test_img + np.random.randn(512, 512) * 10  # 添加噪声

    # 测试PSNR
    psnr = calculate_psnr(test_img, test_img_noisy)
    print(f"\nPSNR测试: {psnr:.2f} dB")

    # 测试SSIM
    ssim = calculate_ssim(test_img, test_img_noisy)
    print(f"SSIM测试: {ssim:.4f}")

    # 生成完整报告
    print("\n生成质量报告:")
    report = generate_quality_report(test_img_noisy, test_img, "test_image.png")
    print(format_quality_report_text(report))
