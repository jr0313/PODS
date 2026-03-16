"""
科学数据导出模块
Scientific Data Export for Research and Publication

导出渲染参数、质量指标到CSV/JSON，生成LaTeX格式报告

作者: 卫星渲染系统
版本: 2.0
"""

import json
import csv
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any
import numpy as np


class ScientificDataExporter:
    """科学数据导出器"""

    def __init__(self, output_dir: Path):
        """
        初始化导出器

        Args:
            output_dir: 输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_render_params_csv(
        self,
        params: Dict,
        filename: str = "render_parameters.csv"
    ) -> Path:
        """
        导出渲染参数到CSV文件

        Args:
            params: 渲染参数字典
            filename: 输出文件名

        Returns:
            输出文件路径
        """
        output_path = self.output_dir / filename

        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Parameter', 'Value', 'Unit', 'Description'])

            # 定义参数及其单位和描述
            param_definitions = {
                'LIGHT_ENERGY': ('W/m²', '太阳光照强度'),
                'SUN_ANGLE': ('rad', '太阳角直径'),
                'RAD_FU': ('degree', '光照俯角'),
                'RAD_CE': ('degree', '光照侧角'),
                'orbit_altitude_km': ('km', '轨道高度'),
                'sun_distance_au': ('AU', '太阳距离'),
                'FOV': ('degree', '相机视场角'),
                'resolution_x': ('pixel', '水平分辨率'),
                'resolution_y': ('pixel', '垂直分辨率'),
                'samples': ('count', 'Cycles采样数'),
                'earth_light_energy': ('arbitrary', '地球反射光强度'),
                'exposure': ('EV', '曝光补偿'),
                'enable_denoising': ('boolean', 'AI降噪器'),
                'enable_motion_blur': ('boolean', '运动模糊'),
                'enable_physics_lighting': ('boolean', '物理准确光照'),
            }

            for key, value in params.items():
                if key.startswith('_'):
                    continue  # 跳过元数据字段

                unit, description = param_definitions.get(key, ('', ''))

                # 格式化值
                if isinstance(value, bool):
                    value_str = 'Yes' if value else 'No'
                elif isinstance(value, float):
                    value_str = f'{value:.6f}'
                elif isinstance(value, (list, dict)):
                    value_str = json.dumps(value)
                else:
                    value_str = str(value)

                writer.writerow([key, value_str, unit, description])

        print(f"✅ 渲染参数已导出: {output_path}")
        return output_path

    def export_render_params_json(
        self,
        params: Dict,
        filename: str = "render_parameters.json"
    ) -> Path:
        """
        导出渲染参数到JSON文件

        Args:
            params: 渲染参数字典
            filename: 输出文件名

        Returns:
            输出文件路径
        """
        output_path = self.output_dir / filename

        # 添加时间戳和版本信息
        export_data = {
            'metadata': {
                'export_time': datetime.now().isoformat(),
                'version': '2.0',
                'format': 'Satellite Rendering Parameters'
            },
            'parameters': params
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)

        print(f"✅ 渲染参数已导出: {output_path}")
        return output_path

    def export_quality_metrics_csv(
        self,
        metrics_list: List[Dict],
        filename: str = "quality_metrics.csv"
    ) -> Path:
        """
        导出图像质量指标到CSV文件

        Args:
            metrics_list: 质量指标列表（每张图像一个字典）
            filename: 输出文件名

        Returns:
            输出文件路径
        """
        if not metrics_list:
            print("⚠️ 没有质量指标可导出")
            return None

        output_path = self.output_dir / filename

        # 提取所有可能的列名
        all_keys = set()
        for metrics in metrics_list:
            all_keys.update(self._flatten_dict(metrics).keys())

        all_keys = sorted(all_keys)

        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=all_keys)
            writer.writeheader()

            for metrics in metrics_list:
                flat_metrics = self._flatten_dict(metrics)
                writer.writerow(flat_metrics)

        print(f"✅ 质量指标已导出: {output_path} ({len(metrics_list)} 张图像)")
        return output_path

    def _flatten_dict(self, d: Dict, parent_key: str = '', sep: str = '.') -> Dict:
        """
        扁平化嵌套字典

        Args:
            d: 输入字典
            parent_key: 父键名
            sep: 分隔符

        Returns:
            扁平化的字典
        """
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k

            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            elif isinstance(v, list):
                # 列表转换为字符串
                items.append((new_key, json.dumps(v)))
            else:
                items.append((new_key, v))

        return dict(items)

    # LaTeX报告生成功能已移除

    def export_batch_summary(
        self,
        render_sessions: List[Dict],
        filename: str = "batch_summary.csv"
    ) -> Path:
        """
        导出批量渲染汇总

        Args:
            render_sessions: 渲染会话列表
            filename: 输出文件名

        Returns:
            输出文件路径
        """
        output_path = self.output_dir / filename

        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Session ID', 'Date', 'Frames', 'Resolution',
                'Samples', 'Light Energy', 'Quality Score',
                'Render Time (min)', 'Output Dir'
            ])

            for session in render_sessions:
                writer.writerow([
                    session.get('session_id', ''),
                    session.get('date', ''),
                    session.get('num_frames', 0),
                    f"{session.get('resolution_x', 0)}x{session.get('resolution_y', 0)}",
                    session.get('samples', 0),
                    session.get('light_energy', 'N/A'),
                    session.get('quality_score', 'N/A'),
                    session.get('render_time_min', 'N/A'),
                    session.get('output_dir', '')
                ])

        print(f"✅ 批量汇总已导出: {output_path} ({len(render_sessions)} 个会话)")
        return output_path


def export_complete_dataset(
    output_dir: Path,
    render_params: Dict,
    quality_metrics: Optional[List[Dict]] = None,
    export_formats: List[str] = ['csv', 'json']
) -> Dict[str, Path]:
    """
    导出完整数据集

    Args:
        output_dir: 输出目录
        render_params: 渲染参数
        quality_metrics: 质量指标列表
        export_formats: 导出格式列表

    Returns:
        导出文件路径字典
    """
    exporter = ScientificDataExporter(output_dir)
    exported_files = {}

    print("\n" + "="*70)
    print("🔬 导出科学数据集")
    print("="*70)

    # 导出渲染参数
    if 'csv' in export_formats:
        exported_files['params_csv'] = exporter.export_render_params_csv(render_params)

    if 'json' in export_formats:
        exported_files['params_json'] = exporter.export_render_params_json(render_params)

    # 导出质量指标
    if quality_metrics and 'csv' in export_formats:
        exported_files['quality_csv'] = exporter.export_quality_metrics_csv(quality_metrics)

    # LaTeX报告生成功能已移除

    print("="*70)
    print(f"✅ 数据导出完成，共 {len(exported_files)} 个文件\n")

    return exported_files


if __name__ == '__main__':
    # 测试代码
    print("="*70)
    print("科学数据导出模块测试")
    print("="*70)

    # 创建测试数据
    test_params = {
        'LIGHT_ENERGY': 2000.5,
        'SUN_ANGLE': 0.0091,
        'RAD_FU': 80,
        'RAD_CE': 80,
        'orbit_altitude_km': 400.0,
        'sun_distance_au': 1.0,
        'FOV': 60,
        'resolution_x': 1280,
        'resolution_y': 1280,
        'samples': 256,
        'enable_physics_lighting': True,
        'enable_denoising': True,
        'exposure': 0.5,
    }

    test_quality_metrics = [
        {
            'image_name': 'frame_0000.png',
            'snr_analysis': {'snr_db': 35.2},
            'noise_analysis': {'estimated_noise_level': 0.012},
            'contrast_analysis': {'rms_contrast': 0.45},
            'statistics': {'mean': 127.5}
        },
        {
            'image_name': 'frame_0001.png',
            'snr_analysis': {'snr_db': 36.8},
            'noise_analysis': {'estimated_noise_level': 0.010},
            'contrast_analysis': {'rms_contrast': 0.48},
            'statistics': {'mean': 130.2}
        }
    ]

    # 创建测试输出目录
    test_output_dir = Path('test_export')
    test_output_dir.mkdir(exist_ok=True)

    # 测试导出
    exported = export_complete_dataset(
        output_dir=test_output_dir,
        render_params=test_params,
        quality_metrics=test_quality_metrics,
        export_formats=['csv', 'json', 'latex']
    )

    print("\n导出的文件:")
    for name, path in exported.items():
        print(f"  • {name}: {path}")
