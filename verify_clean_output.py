"""
验证彩色图和真值图是否一致

当所有中途操作节点都关闭时，彩色图和真值图理论上应该内容一致（除了颜色模式）
"""
import os
import numpy as np
from PIL import Image
import json

def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def rgb_to_grayscale(rgb_image):
    """
    将 RGB 图像转换为灰度图（使用标准转换公式）
    Y = 0.299*R + 0.587*G + 0.114*B
    """
    return 0.299 * rgb_image[:, :, 0] + 0.587 * rgb_image[:, :, 1] + 0.114 * rgb_image[:, :, 2]

def compare_images(color_path, clean_path, output_dir, frame_idx):
    """
    比较彩色图和真值图的差异

    参数:
        color_path: 彩色图路径
        clean_path: 真值图路径
        output_dir: 输出目录
        frame_idx: 帧索引
    """
    # 检查文件是否存在
    if not os.path.exists(color_path):
        print(f"❌ 彩色图不存在: {color_path}")
        return None
    if not os.path.exists(clean_path):
        print(f"❌ 真值图不存在: {clean_path}")
        return None

    # 读取图像
    color_img = Image.open(color_path).convert('RGB')
    clean_img = Image.open(clean_path).convert('L')  # 灰度

    # 转换为 NumPy 数组（归一化到 [0, 1]）
    color_array = np.array(color_img).astype(np.float32) / 255.0
    clean_array = np.array(clean_img).astype(np.float32) / 255.0

    # 将彩色图转换为灰度
    color_gray = rgb_to_grayscale(color_array)

    # 计算差异
    diff = np.abs(color_gray - clean_array)

    # 统计信息
    mean_diff = np.mean(diff)
    max_diff = np.max(diff)
    min_diff = np.min(diff)
    std_diff = np.std(diff)

    # 计算 PSNR（峰值信噪比）
    mse = np.mean((color_gray - clean_array) ** 2)
    if mse > 0:
        psnr = 10 * np.log10(1.0 / mse)
    else:
        psnr = float('inf')

    # 计算 SSIM（结构相似性）的简化版本
    mean_color = np.mean(color_gray)
    mean_clean = np.mean(clean_array)
    brightness_diff = abs(mean_color - mean_clean)

    # 输出结果
    print(f"\n{'='*70}")
    print(f"帧 {frame_idx} 差异分析")
    print(f"{'='*70}")
    print(f"彩色图: {color_path}")
    print(f"真值图: {clean_path}")
    print(f"\n📊 统计信息:")
    print(f"   平均差异: {mean_diff:.6f} ({mean_diff*100:.4f}%)")
    print(f"   最大差异: {max_diff:.6f} ({max_diff*100:.4f}%)")
    print(f"   最小差异: {min_diff:.6f} ({min_diff*100:.4f}%)")
    print(f"   标准差:   {std_diff:.6f}")
    print(f"\n📈 质量指标:")
    print(f"   PSNR: {psnr:.2f} dB {'(完全一致)' if psnr == float('inf') else ''}")
    print(f"   亮度差异: {brightness_diff:.6f} ({brightness_diff*100:.4f}%)")
    print(f"\n✅ 评估:")

    if mean_diff < 0.001:  # 差异小于 0.1%
        print(f"   图像几乎完全一致（差异 < 0.1%）")
        status = "excellent"
    elif mean_diff < 0.01:  # 差异小于 1%
        print(f"   图像高度一致（差异 < 1%）")
        status = "good"
    elif mean_diff < 0.05:  # 差异小于 5%
        print(f"   图像基本一致（差异 < 5%）")
        status = "fair"
    else:
        print(f"   ⚠️  图像存在明显差异（差异 >= 5%）")
        status = "poor"

    # 保存差异图（用于可视化）
    diff_img = (diff * 255).astype(np.uint8)
    diff_pil = Image.fromarray(diff_img, mode='L')
    diff_path = os.path.join(output_dir, f"diff_{frame_idx:04d}.png")
    os.makedirs(output_dir, exist_ok=True)
    diff_pil.save(diff_path)
    print(f"\n💾 差异图已保存: {diff_path}")
    print(f"   (白色 = 最大差异，黑色 = 无差异)")

    return {
        'frame': frame_idx,
        'mean_diff': mean_diff,
        'max_diff': max_diff,
        'psnr': psnr,
        'brightness_diff': brightness_diff,
        'status': status
    }

def check_config_settings(config):
    """
    检查配置中是否所有中途操作都已关闭
    """
    print("\n🔍 检查配置设置...")

    # 需要关闭的配置项
    should_be_disabled = {
        'enable_glare1': '光效（雾化泛光）',
        'enable_lens_flare': '镜头光晕',
        'enable_chromatic_aberration': '光学色散',
        'enable_color_correction': '颜色校正',
        'enable_rgb_curves': 'RGB曲线',
        'sensor_noise_enabled': '传感器噪声',
        'enable_glare_colorramp': 'ColorRamp 压制',
    }

    # 需要为 0 的配置项
    should_be_zero = {
        'exposure': '合成器曝光',
        'SCENE_EXPOSURE': '场景曝光',
    }

    all_clean = True

    print("\n📋 中途操作节点状态:")
    for key, name in should_be_disabled.items():
        value = config.get(key, False)
        status = "✅ 已关闭" if not value else "⚠️  已启用"
        print(f"   {name}: {status}")
        if value:
            all_clean = False

    print("\n📋 曝光设置:")
    for key, name in should_be_zero.items():
        value = config.get(key, 0.0)
        status = "✅ 为 0" if value == 0.0 else f"⚠️  为 {value}"
        print(f"   {name}: {status}")
        if value != 0.0:
            all_clean = False

    if all_clean:
        print("\n✅ 所有中途操作都已关闭，理论上输出应该一致")
    else:
        print("\n⚠️  存在已启用的中途操作，输出可能不一致")

    return all_clean

def main():
    """主函数"""
    # 读取配置
    config_path = r"E:\Code\blender\render_config.json"
    print(f"📄 读取配置: {config_path}")
    config = load_config(config_path)

    # 检查配置
    config_clean = check_config_settings(config)

    # 获取输出目录
    output_base = config.get('output_dir', r'E:\jr\1')
    color_dir = os.path.join(output_base, 'Data_Real')
    clean_dir = os.path.join(output_base, 'Data_BW_Clean')
    diff_dir = os.path.join(output_base, 'Diff_Analysis')

    print(f"\n📂 输出目录:")
    print(f"   彩色图: {color_dir}")
    print(f"   真值图: {clean_dir}")
    print(f"   差异图: {diff_dir}")

    # 检查目录是否存在
    if not os.path.exists(color_dir):
        print(f"\n❌ 彩色图目录不存在: {color_dir}")
        return
    if not os.path.exists(clean_dir):
        print(f"\n❌ 真值图目录不存在: {clean_dir}")
        return

    # 获取所有彩色图
    color_files = sorted([f for f in os.listdir(color_dir) if f.endswith('.png')])
    if not color_files:
        print(f"\n❌ 彩色图目录为空: {color_dir}")
        return

    print(f"\n📊 找到 {len(color_files)} 张图像，开始分析...")

    # 比较所有图像
    results = []
    for color_file in color_files[:5]:  # 只分析前5张（可以修改）
        # 提取帧索引
        frame_idx = int(color_file.split('.')[0])

        # 构建路径
        color_path = os.path.join(color_dir, color_file)
        clean_path = os.path.join(clean_dir, f"clean_{frame_idx:04d}.png")

        # 比较图像
        result = compare_images(color_path, clean_path, diff_dir, frame_idx)
        if result:
            results.append(result)

    # 总结报告
    if results:
        print(f"\n{'='*70}")
        print(f"总结报告（{len(results)} 帧）")
        print(f"{'='*70}")
        avg_mean_diff = np.mean([r['mean_diff'] for r in results])
        avg_psnr = np.mean([r['psnr'] for r in results if r['psnr'] != float('inf')])
        avg_brightness_diff = np.mean([r['brightness_diff'] for r in results])

        print(f"\n📊 平均统计:")
        print(f"   平均差异: {avg_mean_diff:.6f} ({avg_mean_diff*100:.4f}%)")
        print(f"   平均 PSNR: {avg_psnr:.2f} dB")
        print(f"   平均亮度差异: {avg_brightness_diff:.6f} ({avg_brightness_diff*100:.4f}%)")

        excellent_count = sum(1 for r in results if r['status'] == 'excellent')
        good_count = sum(1 for r in results if r['status'] == 'good')
        fair_count = sum(1 for r in results if r['status'] == 'fair')
        poor_count = sum(1 for r in results if r['status'] == 'poor')

        print(f"\n📈 质量分布:")
        print(f"   几乎完全一致: {excellent_count}/{len(results)}")
        print(f"   高度一致:     {good_count}/{len(results)}")
        print(f"   基本一致:     {fair_count}/{len(results)}")
        print(f"   明显差异:     {poor_count}/{len(results)}")

        if config_clean and avg_mean_diff < 0.01:
            print(f"\n✅ 结论: 所有操作都已关闭，输出图像高度一致（如预期）")
        elif not config_clean:
            print(f"\n⚠️  结论: 存在已启用的中途操作，这可能是差异的原因")
        else:
            print(f"\n⚠️  结论: 配置已清理，但输出仍有差异，可能是色彩管理或渲染路径导致")

if __name__ == '__main__':
    main()
