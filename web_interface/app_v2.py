"""
🌐 卫星渲染Web控制台 v2.0 - 改进版
功能：配置管理 + 结果查看 + 参数对比
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import json
import os
from pathlib import Path
from datetime import datetime
import shutil
import subprocess
import threading
import queue
import time
import copy

try:
    import psutil  # type: ignore
except ImportError:
    psutil = None

app = Flask(__name__)

# 配置路径
BASE_DIR = Path(__file__).parent.parent
CONFIG_DIR = BASE_DIR / "configs"  # 保存多个配置预设
ACTIVE_CONFIG = BASE_DIR / "render_config.json"  # 当前激活的配置
BLENDER_PATH = r"E:\Blender 4.5\blender.exe"  # Blender可执行文件路径
SATELLITE_SCRIPT = BASE_DIR / "satellite.py"  # 渲染脚本路径
BLEND_FILE = r"E:\jr\try1\model\Aqua1.blend"  # 默认场景文件（可在配置中覆盖）

def get_output_dir():
    """从配置文件动态读取输出目录"""
    try:
        if ACTIVE_CONFIG.exists():
            with open(ACTIVE_CONFIG, 'r', encoding='utf-8') as f:
                config = json.load(f)
                output_dir = config.get('output_dir', r"E:\jr\1")
                return Path(output_dir)
    except Exception:
        pass
    return Path(r"E:\jr\1")  # 默认值

# 渲染任务状态
render_status = {
    "running": False,
    "progress": 0,
    "message": "就绪",
    "logs": [],
    "process": None
}


def _terminate_child_processes(proc):
    """尝试终止/杀死由 Blender 进程衍生的子进程。"""
    if psutil is None or proc is None:
        return

    try:
        parent = psutil.Process(proc.pid)
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return

    children = parent.children(recursive=True)
    if not children:
        return

    for child in children:
        try:
            child.terminate()
        except psutil.Error:
            pass

    _, alive = psutil.wait_procs(children, timeout=2)
    for child in alive:
        try:
            child.kill()
        except psutil.Error:
            pass


def _force_kill_process_tree(proc):
    """在温和终止失败后，强制结束整个进程树。"""
    _terminate_child_processes(proc)

    if os.name == "nt" and proc is not None:
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
        except Exception:
            pass

    if proc is not None:
        try:
            proc.kill()
        except Exception:
            pass


def terminate_render_process(proc, wait_timeout=5):
    """终止渲染进程，并在必要时强制杀死。返回 termination 状态。"""
    if proc is None:
        return "missing"

    if proc.poll() is not None:
        return "already_stopped"

    _terminate_child_processes(proc)

    try:
        proc.terminate()
        proc.wait(timeout=wait_timeout)
        _terminate_child_processes(proc)
        return "terminated"
    except subprocess.TimeoutExpired:
        _force_kill_process_tree(proc)
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
        return "killed"
    except Exception:
        _force_kill_process_tree(proc)
        raise


# 确保目录存在
CONFIG_DIR.mkdir(exist_ok=True)

# 默认配置
DEFAULT_CONFIG = {
    # ===== 数据源选择 =====
    "data_source": "STK",  # 数据源类型：STK（轨道仿真）或 SPEEDPLUS（固定姿态）

    # ===== SPEED+ 专用配置 =====
    "speedplus_camera_position": [0, 0, 10],  # SPEED+模式下相机固定位置 [x, y, z]（米）
    "speedplus_scale_factor": 0.01,  # SPEED+数据缩放因子（0.01=缩小100倍）
    "speedplus_use_axis_conversion": True,  # SPEED+使用坐标系转换（CV坐标系→Blender坐标系）

    "RAD_FU": 80,
    "RAD_CE": 80,
    # 主光源（太阳光）
    "ENERA": 1000,
    "ENERB": 3000,
    "LIGHT_ENERGY": None,  # 固定光照强度（None表示使用随机）
    "light_energy_random": True,  # 启用光照强度随机模式
    "LIGHT_TYPE": "SUN",  # 光源类型：强制为 SUN（平行光，模拟太阳）
    "SUN_ANGLE": 0.0091,  # Sun 光源角度（弧度），默认 0.0091 ≈ 0.52°（真实太阳视角）
    "LIGHT_DISTANCE": 10000.0,  # 光源距离（米），仅对POINT类型有效（已弃用）

    # ===== 地球反射光（Earth Bounce Light）=====
    "enable_earth_light": True,           # 启用地球反射光
    "earth_light_auto": True,             # 自动模式：根据卫星轨道高度自动计算参数
    "earth_light_energy": 50,             # 地球反射光强度（手动模式，建议范围：20-200）
    "earth_light_energy_random": False,   # 地球反射光随机模式
    "earth_light_energy_min": 20,         # 地球反射光最小强度（随机模式）
    "earth_light_energy_max": 200,        # 地球反射光最大强度（随机模式）
    "earth_light_size": 50,               # 区域光尺寸（手动模式，米，越大越柔和）
    "earth_light_color": [0.7, 0.85, 1.0],  # 地球反射光颜色（蓝白色）
    "earth_light_distance": 100,          # 地球反射光距离卫星的距离（手动模式，米）
    # 自动模式高级参数
    "earth_light_distance_factor": 0.8,   # 自动模式：距离系数（0.7-0.9，光源放在轨道半径的百分比处）
    "earth_light_energy_base": 100.0,     # 自动模式：基准强度（在400km轨道高度的强度）

    # ===== 相机设置 =====
    "FOV": 60,

    # 景深设置
    "enable_dof": False,                  # 启用景深效果
    "camera_fstop": 2.8,                  # 光圈大小（F-stop，越小虚化越强）
    "camera_focus_distance": 10.0,        # 对焦距离（米）
    "camera_autofocus": True,             # 自动对焦到跟踪目标
    "camera_aperture_blades": 6,          # 光圈叶片数（影响焦外光斑形状）

    # 镜头参数
    "camera_focal_length": 50,            # 焦距（mm）
    "camera_sensor_width": 36.0,          # 传感器宽度（mm，全画幅36mm）
    "camera_sensor_fit": "AUTO",          # 传感器适配模式（AUTO/HORIZONTAL/VERTICAL）

    # 镜头畸变
    "enable_lens_distortion": False,      # 启用镜头畸变
    "lens_distortion_k1": 0.0,            # 径向畸变系数1（桶形/枕形畸变）
    "lens_distortion_k2": 0.0,            # 径向畸变系数2
    "lens_distortion_dispersion": 0.0,    # 色散强度

    # 渲染参数
    "NUM": 5,
    "START": 0,
    "STEP": 400,
    "resolution_x": 1280,
    "resolution_y": 1280,
    "samples": 256,

    # 光晕特效：雾化泛光（FOG_GLOW）
    "enable_glare1": True,        # 是否启用雾化光效
    "glare1_threshold": 0.8,      # 光晕阈值（0.0-1.0，只有亮度超过此值的像素才会产生光晕）
    "glare1_mix": 0.4,
    "glare1_size": 4,
    "glare1_remap_shadow": 0.7,   # 雾化光晕亮度重映射：暗部截断（低于此值不发光）
    "glare1_remap_highlight": 0.85,  # 雾化光晕亮度重映射：亮部起始（高于此值强烈发光）
    "blur_size_pre_glare": 6,      # Glare 前的高斯模糊半径
    "glare_mix_strength": 1.0,     # 光效叠加强度
    "enable_glare_colorramp": True,  # 是否启用 ColorRamp 压制光效
    "glare_ramp_shadow_position": 0.15,   # ColorRamp 黑场
    "glare_ramp_highlight_position": 0.85, # ColorRamp 白场

    "enable_global_bbox": False,
    "global_bbox_class_id": 99,

    # 色彩管理
    "enable_color_management": True,     # 启用色彩管理（关闭则使用Blender默认设置）
    "view_transform": "AgX",             # 色彩空间变换
    "exposure": 0.0,                     # 合成器曝光（在光效计算后应用）
    "SCENE_EXPOSURE": 0.0,               # 场景曝光（在色彩管理阶段应用，影响光效计算）
    "look_preset": "AgX - Punchy",
    "output_dir": str(get_output_dir() / "1.l"),
    "blend_file": str(BLEND_FILE),  # Blender场景文件路径

    # ===== 相机传感器模拟 =====
    "sensor_noise_enabled": False,               # 启用传感器噪声
    "shot_noise_scale": 0.01,                    # 散粒噪声强度（泊松分布，与亮度成正比）
    "shot_noise_scale_random": False,            # 散粒噪声随机模式
    "shot_noise_scale_min": 0.005,               # 散粒噪声最小值（随机模式）
    "shot_noise_scale_max": 0.05,                # 散粒噪声最大值（随机模式）
    "read_noise_std": 0.005,                     # 读出噪声标准差（高斯分布，固定值）
    "read_noise_std_random": False,              # 读出噪声随机模式
    "read_noise_std_min": 0.002,                 # 读出噪声最小值（随机模式）
    "read_noise_std_max": 0.02,                  # 读出噪声最大值（随机模式）
    "sensor_hot_pixels": False,                  # 启用热像素（坏点）
    "sensor_hot_pixels_amount": 0.001,           # 热像素密度

    # ===== 镜头光晕效果 =====
    "enable_lens_flare": False,                  # 启用镜头光晕
    "lens_flare_threshold": 0.7,                 # 光晕阈值（只有亮度超过此值的像素才会产生鬼影）
    "lens_flare_intensity": 0.3,                 # 光晕强度
    "lens_flare_intensity_random": False,        # 光晕强度随机模式
    "lens_flare_intensity_min": 0.1,             # 光晕强度最小值（随机模式）
    "lens_flare_intensity_max": 0.5,             # 光晕强度最大值（随机模式）
    "lens_flare_ghosts": 4,                      # 鬼影数量
    "lens_flare_dispersal": 0.3,                 # 鬼影分散度

    # ===== 高对比度（Crush Blacks）控制 =====
    "enable_color_correction": False,  # 启用颜色校正（Lift/Gamma/Gain）
    "contrast_lift": -0.15,            # 暗部偏移（负数压暗，模拟无大气散射）
    "contrast_gamma": 1.15,            # 中间调（>1 提亮）
    "contrast_gain": 1.25,             # 高光提亮（>1 更亮，强烈阳光）

    "enable_rgb_curves": False,        # 启用RGB曲线（S曲线增强对比）
    "curve_shadow_input": 0.25,        # 暗部控制点输入位置
    "curve_shadow_output": 0.12,       # 暗部控制点输出值（压暗）
    "curve_highlight_input": 0.75,     # 亮部控制点输入位置
    "curve_highlight_output": 0.88,    # 亮部控制点输出值（提亮）

    # ===== Alpha遮罩边缘保护 =====
    "edge_erode_distance": 1,          # 腐蚀距离（像素，向内收缩遮罩）
    "edge_blur_size": 5,               # 羽化范围（像素，模糊遮罩边界）

    # 渲染优化
    "enable_denoising": True,          # 启用AI降噪器（OPTIX for RTX GPU）

    # ===== 透明阴影（Transparent Shadows）=====
    "enable_transparent_shadows": False,  # 启用透明阴影（透明材质投射真实阴影）

    # ===== 光程设置（Light Paths）=====
    "enable_light_paths": False,          # 启用自定义光程设置
    "light_path_max_bounces": 8,          # 总反弹次数（1-128，默认8适合太空场景）
    "light_path_diffuse_bounces": 2,      # 漫反射反弹（0-128，卫星表面多为金属，设为2）
    "light_path_glossy_bounces": 4,       # 光泽反射反弹（0-128，金属表面需要较多）
    "light_path_transmission_bounces": 8, # 透射反弹（0-128，玻璃等透明材质）
    "light_path_volume_bounces": 0,       # 体积散射反弹（0-128，太空无大气设为0）
    "light_path_transparent_bounces": 8,  # 透明材质反弹（0-128）

    # ===== 光学色散（Chromatic Aberration）=====
    "enable_chromatic_aberration": False,    # 启用光学色散（红蓝溢色）
    "chromatic_aberration_dispersion": 0.01, # 色散强度（0.0-0.1，建议0.005-0.02）
    "chromatic_aberration_random": False,    # 色散随机模式
    "chromatic_aberration_min": 0.005,       # 色散最小值（随机模式）
    "chromatic_aberration_max": 0.03,        # 色散最大值（随机模式）

    # ===== 运动模糊（Motion Blur）=====
    "enable_motion_blur": False,             # 启用运动模糊
    "motion_blur_shutter": 0.5,              # 快门时间（0.0-1.0，相对于帧时间）
    "motion_blur_shutter_random": False,     # 快门时间随机模式
    "motion_blur_shutter_min": 0.3,          # 快门时间最小值（随机模式）
    "motion_blur_shutter_max": 0.8,          # 快门时间最大值（随机模式）
    "motion_blur_position": "CENTER",        # 运动模糊位置（CENTER, START, END）

    # 输出控制
    "enable_color": True,
    "enable_bw": True,
    "enable_bw_clean": True,  # 纯净真值图（无光效噪点）
    "enable_mask": False,  # 二值掩码（背景黑色，物体纯白）
    "enable_exr": True,
    "enable_motion_vector": False,  # 运动矢量（光流真值）
    "enable_normal": False,  # 表面法线（相机空间，用于位姿估计）
    "enable_labels": True,
    "enable_obb": False,  # OBB 3D标签
    "enable_obb_2d": False,  # OBB 2D投影标签（简化版，不需要相机参数）
    "enable_area_ratio": False,
    "enable_pose_data": False,  # 保存位置姿态数据到CSV

    # 🔍 渲染流程可视化（调试模式）
    "enable_pipeline_visualization": False,  # 输出每个处理阶段的图像

    # ===== 材料老化模拟 =====
    "enable_material_aging": False,           # 启用材料老化
    "aging_mode": "days",                     # "days" 或 "ratio"
    "aging_days": 365,                        # 在轨天数（0-3650）
    "aging_ratio": 0.3,                       # 或直接指定老化比例（0.0-1.0）
    "aging_random": False,                    # 每帧随机老化（数据增强）
    "aging_random_min": 0,                    # 随机范围最小值（天数）
    "aging_random_max": 1095,                 # 随机范围最大值（天数，3年）

    # 不同材料的老化速率系数
    "aging_rate_solar_panel": 2.0,            # 太阳能帆板老化最快
    "aging_rate_mli": 1.5,                    # 多层绝缘材料
    "aging_rate_coating": 1.2,                # 白色涂层
    "aging_rate_metal": 0.5,                  # 金属表面最慢
    "aging_rate_default": 1.0,                # 默认速率

    # ===== 物理准确光照系统 =====
    "enable_physics_lighting": False,         # 启用物理准确光照（覆盖手动光照配置）
    "orbit_altitude_km": 400.0,               # 轨道高度（公里），用于计算光照
    "sun_distance_au": 1.0,                   # 太阳距离（天文单位），1.0为地球轨道
    "sun_elevation_angle": 0.0,               # 太阳俯角（度），0为正对太阳

    # ===== 自适应采样策略 =====
    "enable_adaptive_sampling": False,        # 启用自适应采样（根据场景复杂度调整采样数）
    "adaptive_target_quality": "high",        # 目标质量：low, medium, high, ultra
    "adaptive_base_samples": 256,             # 基准采样数

    # ===== 图像质量评估 =====
    "enable_quality_assessment": False,       # 渲染完成后自动进行质量评估
    "quality_assessment_metrics": ["psnr", "ssim", "snr", "noise", "contrast"],  # 评估指标

    # ===== 科学数据导出 =====
    "enable_scientific_export": False,        # 自动导出科学数据（CSV/JSON）
    "export_formats": ["csv", "json"],        # 导出格式列表
    "export_output_dir": "",                  # 数据导出目录（留空则使用output_dir/scientific_data）

    # ===== 物体配置（YOLO标签 + 材料类型）=====
    "obj_config": {
        "Body": {
            "class_id": 0,                    # YOLO类别ID（null或不填则不输出标签）
            "material_type": "coating"        # 材料类型：solar_panel, mli, coating, metal, default
        },
        "panel": {
            "class_id": 1,
            "material_type": "solar_panel"
        },
        "tex_01": {
            "class_id": 2,
            "material_type": "default"
        }
    },

    # ===== 向后兼容：旧的YOLO映射格式 =====
    "obj_class_mapping": {
        "Body": 0,      # 卫星主体
        "panel": 1,     # 太阳能帆板
        "tex_01": 2     # 其他部件
    }
}


def build_config_with_defaults(overrides=None):
    """返回带有默认值的配置副本"""
    config = copy.deepcopy(DEFAULT_CONFIG)
    if overrides:
        config.update(overrides)
    return config


@app.route('/')
def index():
    """主页面"""
    return render_template('index_v2.html')


@app.route('/api/config/save', methods=['POST'])
def save_config():
    """保存配置（可选保存为预设）"""
    data = request.json or {}
    incoming_config = data.get('config') or {}
    preset_name = (data.get('preset_name', '') or '').strip()

    # 读取当前配置（如果存在），用于保留未在前端编辑的字段（如obj_config）
    current_config = {}
    if ACTIVE_CONFIG.exists():
        try:
            with open(ACTIVE_CONFIG, 'r', encoding='utf-8') as f:
                current_config = json.load(f)
        except:
            pass

    # 以当前配置为基础（而不是DEFAULT_CONFIG），这样可以保留物体配置
    config_to_save = copy.deepcopy(current_config) if current_config else copy.deepcopy(DEFAULT_CONFIG)

    # 深度合并incoming_config（处理嵌套字典）
    def deep_merge(base, updates):
        """深度合并字典，保留未更新的嵌套字段"""
        for key, value in updates.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                # 递归合并嵌套字典
                deep_merge(base[key], value)
            else:
                # 直接覆盖
                base[key] = value

    deep_merge(config_to_save, incoming_config)

    # 确保所有DEFAULT_CONFIG中的新增字段都存在
    for key, value in DEFAULT_CONFIG.items():
        if key not in config_to_save:
            config_to_save[key] = copy.deepcopy(value)

    # 保存为激活配置
    try:
        with open(ACTIVE_CONFIG, 'w', encoding='utf-8') as f:
            json.dump(config_to_save, f, indent=4, ensure_ascii=False)

        # 如果提供了预设名称，也保存为预设
        if preset_name:
            preset_path = CONFIG_DIR / f"{preset_name}.json"
            with open(preset_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'name': preset_name,
                    'created': datetime.now().isoformat(),
                    'config': config_to_save
                }, f, indent=4, ensure_ascii=False)

            return jsonify({
                "status": "success",
                "message": f"✅ 配置已保存！\n- 激活配置: render_config.json\n- 预设: {preset_name}",
                "config_path": str(ACTIVE_CONFIG),
                "preset_path": str(preset_path)
            })

        return jsonify({
            "status": "success",
            "message": f"✅ 配置已保存到: {ACTIVE_CONFIG}",
            "config_path": str(ACTIVE_CONFIG)
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/config/load')
def load_config():
    """加载当前激活的配置"""
    config = build_config_with_defaults()
    if ACTIVE_CONFIG.exists():
        try:
            with open(ACTIVE_CONFIG, 'r', encoding='utf-8') as f:
                stored = json.load(f)
                config.update(stored)
        except Exception as e:
            print(f"⚠️ 读取配置文件失败: {e}")
    return jsonify(config)


@app.route('/api/presets/list')
def list_presets():
    """列出所有保存的预设"""
    presets = []
    for preset_file in CONFIG_DIR.glob("*.json"):
        try:
            with open(preset_file, 'r', encoding='utf-8') as f:
                preset = json.load(f)
                presets.append({
                    'filename': preset_file.stem,
                    'name': preset.get('name', preset_file.stem),
                    'created': preset.get('created', '未知'),
                    'preview': {
                        'FOV': preset.get('config', {}).get('FOV', 0),
                        'frames': preset.get('config', {}).get('NUM', 0),
                        'resolution': f"{preset.get('config', {}).get('resolution_x', 0)}x{preset.get('config', {}).get('resolution_y', 0)}"
                    }
                })
        except:
            pass

    return jsonify(presets)


@app.route('/api/presets/load/<preset_name>')
def load_preset(preset_name):
    """加载指定预设"""
    preset_path = CONFIG_DIR / f"{preset_name}.json"

    if not preset_path.exists():
        return jsonify({"status": "error", "message": "预设不存在"}), 404

    with open(preset_path, 'r', encoding='utf-8') as f:
        preset = json.load(f)

    return jsonify(build_config_with_defaults(preset.get('config', {})))


@app.route('/api/presets/delete/<preset_name>', methods=['DELETE'])
def delete_preset(preset_name):
    """删除预设"""
    preset_path = CONFIG_DIR / f"{preset_name}.json"

    if preset_path.exists():
        preset_path.unlink()
        return jsonify({"status": "success", "message": f"预设 {preset_name} 已删除"})

    return jsonify({"status": "error", "message": "预设不存在"}), 404


@app.route('/api/outputs/list')
def list_outputs():
    """列出已渲染的图像"""
    outputs = []

    OUTPUT_DIR = get_output_dir()
    if OUTPUT_DIR.exists():
        for output_subdir in OUTPUT_DIR.glob("*"):
            if output_subdir.is_dir():
                data_real = output_subdir / "Data_Real"
                data_bw = output_subdir / "Data_BW"
                data_bw_clean = output_subdir / "Data_BW_Clean"  # 纯净真值图
                data_hdr = output_subdir / "Data_HDR"
                labels = output_subdir / "Labels"
                labels_obb = output_subdir / "Labels_OBB"  # OBB标签

                if data_real.exists():
                    images = sorted(data_real.glob("*.png"))
                    bw_images = sorted(data_bw.glob("*.png")) if data_bw.exists() else []
                    bw_clean_images = sorted(data_bw_clean.glob("*.png")) if data_bw_clean.exists() else []
                    exr_images = sorted(data_hdr.glob("*.exr")) if data_hdr.exists() else []
                    label_files = sorted(labels.glob("*.txt")) if labels.exists() else []
                    obb_files = sorted(labels_obb.glob("*.txt")) if labels_obb.exists() else []

                    outputs.append({
                        "name": output_subdir.name,
                        "path": str(output_subdir),
                        "color_count": len(images),
                        "bw_count": len(bw_images),
                        "bw_clean_count": len(bw_clean_images),
                        "exr_count": len(exr_images),
                        "labels_count": len(label_files),
                        "obb_count": len(obb_files),
                        "preview_images": [
                            f"/outputs/{output_subdir.name}/Data_Real/{img.name}"
                            for img in images[:6]  # 只显示前6张
                        ]
                    })

    return jsonify(outputs)


@app.route('/outputs/<path:filepath>')
def serve_output_file(filepath):
    """提供渲染结果文件"""
    OUTPUT_DIR = get_output_dir()
    file_path = OUTPUT_DIR / filepath
    if file_path.exists():
        return send_from_directory(OUTPUT_DIR, filepath)
    return "File not found", 404


@app.route('/api/quick_presets')
def get_quick_presets():
    """获取快速预设"""
    def preset(name, overrides=None):
        cfg = build_config_with_defaults(overrides)
        cfg["name"] = name
        return cfg

    presets = {
        "default": preset("默认设置"),
        "high_contrast": preset("高对比度（真实太空）", {
            "RAD_FU": 45,
            "RAD_CE": 60,
            "ENERA": 1500,
            "ENERB": 5000,
            "LIGHT_ENERGY": 3000,  # 固定光照强度
            "view_transform": "AgX",
            "exposure": 0.5,
            "look_preset": "AgX - Very High Contrast",
            "enable_color_correction": True,
            "contrast_lift": -0.25,
            "contrast_gamma": 1.2,
            "contrast_gain": 1.4,
            "enable_rgb_curves": True,
            "curve_shadow_output": 0.08,
            "curve_highlight_output": 0.92
        }),
        "soft_light": preset("柔光模式", {
            "RAD_FU": 60,
            "RAD_CE": 45,
            "ENERA": 500,
            "ENERB": 1000,
            "LIGHT_ENERGY": 750,
            "view_transform": "AgX",
            "look_preset": "AgX - Base Contrast",
            "enable_color_correction": False,
            "contrast_lift": 0.0,
            "contrast_gamma": 1.0,
            "contrast_gain": 1.0,
            "enable_rgb_curves": False,
            "curve_shadow_output": 0.2,
            "curve_highlight_output": 0.8
        }),
        "high_quality": preset("高质量（慢）", {
            "resolution_x": 2048,
            "resolution_y": 2048,
            "samples": 512,
            "LIGHT_ENERGY": 2000
        }),
        "clean": preset("纯净模式", {
            "enable_glare1": False,
            "enable_lens_flare": False,
            "enable_chromatic_aberration": False,
            "enable_color_correction": False,
            "enable_rgb_curves": False,
            "sensor_noise_enabled": False,
            "exposure": 0.0,
            "SCENE_EXPOSURE": 0.0,
            "enable_glare_colorramp": False
        })
    }

    return jsonify(presets)


@app.route('/api/compare', methods=['POST'])
def compare_configs():
    """对比两个配置的差异"""
    data = request.json
    config1 = data.get('config1', {})
    config2 = data.get('config2', {})

    differences = {}
    all_keys = set(config1.keys()) | set(config2.keys())

    for key in all_keys:
        val1 = config1.get(key)
        val2 = config2.get(key)

        if val1 != val2:
            differences[key] = {
                'config1': val1,
                'config2': val2
            }

    return jsonify(differences)


def run_blender_render():
    """在后台线程中运行Blender渲染"""
    global render_status

    try:
        render_status["running"] = True
        render_status["message"] = "正在启动Blender..."
        render_status["logs"] = []

        # 检查Blender路径是否存在
        if not Path(BLENDER_PATH).exists():
            render_status["running"] = False
            render_status["message"] = f"错误：找不到Blender ({BLENDER_PATH})"
            render_status["logs"].append(f"❌ 错误：找不到Blender可执行文件")
            render_status["logs"].append(f"📂 查找路径：{BLENDER_PATH}")
            render_status["logs"].append(f"💡 请在app_v2.py中修改BLENDER_PATH变量")
            return

        # 检查脚本路径是否存在
        if not SATELLITE_SCRIPT.exists():
            render_status["running"] = False
            render_status["message"] = f"错误：找不到渲染脚本 ({SATELLITE_SCRIPT})"
            render_status["logs"].append(f"❌ 错误：找不到satellite.py")
            return

        # 从配置文件读取场景文件路径
        blend_file_path = Path(BLEND_FILE)  # 默认值，确保是Path对象
        if ACTIVE_CONFIG.exists():
            try:
                with open(ACTIVE_CONFIG, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                    if 'blend_file' in config and config['blend_file']:
                        blend_file_path = Path(config['blend_file'])
            except Exception as e:
                render_status["logs"].append(f"⚠️ 读取配置文件失败：{e}")

        # 检查场景文件是否存在
        if not blend_file_path.exists():
            render_status["running"] = False
            render_status["message"] = f"错误：找不到场景文件 ({blend_file_path})"
            render_status["logs"].append(f"❌ 错误：找不到Blender场景文件")
            render_status["logs"].append(f"📂 查找路径：{blend_file_path}")
            render_status["logs"].append(f"💡 请在配置中指定正确的.blend文件路径")
            return

        render_status["logs"].append(f"🚀 启动Blender渲染...")
        render_status["logs"].append(f"📂 Blender路径：{BLENDER_PATH}")
        render_status["logs"].append(f"📂 场景文件：{blend_file_path}")
        render_status["logs"].append(f"📄 脚本路径：{SATELLITE_SCRIPT}")
        render_status["logs"].append(f"📄 配置文件：{ACTIVE_CONFIG}")
        render_status["logs"].append(f"{'='*60}")

        # 构建Blender命令（场景文件必须在--background之前）
        cmd = [
            str(BLENDER_PATH),
            str(blend_file_path),  # 场景文件
            "--background",  # 后台模式（无GUI）
            "--python", str(SATELLITE_SCRIPT)  # 执行Python脚本
        ]

        # 启动Blender进程
        render_status["process"] = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace',
            bufsize=1
        )

        render_status["message"] = "渲染中..."

        # 读取输出并更新日志
        for line in render_status["process"].stdout:
            line = line.strip()
            if line:
                render_status["logs"].append(line)
                # 限制日志数量（保留最近1000条）
                if len(render_status["logs"]) > 1000:
                    render_status["logs"] = render_status["logs"][-1000:]

                # 尝试解析进度（如果有的话）
                if "渲染帧" in line or "frame" in line.lower():
                    render_status["message"] = line

        # 等待进程结束
        return_code = render_status["process"].wait()

        if return_code == 0:
            render_status["message"] = "✅ 渲染完成！"
            render_status["progress"] = 100
            render_status["logs"].append(f"\n{'='*60}")
            render_status["logs"].append("✅ 渲染成功完成！")
        else:
            render_status["message"] = f"❌ 渲染失败（退出码：{return_code}）"
            render_status["logs"].append(f"\n{'='*60}")
            render_status["logs"].append(f"❌ 渲染失败（退出码：{return_code}）")

    except Exception as e:
        render_status["message"] = f"❌ 错误：{str(e)}"
        render_status["logs"].append(f"\n{'='*60}")
        render_status["logs"].append(f"❌ 发生异常：{str(e)}")

    finally:
        render_status["running"] = False
        render_status["process"] = None


@app.route('/api/render/start', methods=['POST'])
def start_render():
    """启动渲染任务"""
    global render_status

    if render_status["running"]:
        return jsonify({
            "status": "error",
            "message": "渲染任务正在进行中，请等待完成或先停止当前任务"
        }), 400

    # 检查配置文件是否存在
    if not ACTIVE_CONFIG.exists():
        return jsonify({
            "status": "error",
            "message": "请先保存配置文件！"
        }), 400

    # 重置状态
    render_status["progress"] = 0
    render_status["message"] = "准备启动..."
    render_status["logs"] = []

    # 在后台线程启动渲染
    thread = threading.Thread(target=run_blender_render, daemon=True)
    thread.start()

    return jsonify({
        "status": "success",
        "message": "渲染任务已启动"
    })


@app.route('/api/render/status')
def get_render_status():
    """获取渲染状态"""
    return jsonify({
        "running": render_status["running"],
        "progress": render_status["progress"],
        "message": render_status["message"],
        "logs": render_status["logs"][-100:]  # 只返回最近100条日志
    })


@app.route('/api/render/latest_image')
def get_latest_render_image():
    """获取渲染的图片路径（支持获取所有图片或指定索引）"""
    try:
        # 获取请求参数
        image_type = request.args.get('type', 'color')
        get_all = request.args.get('all', 'false').lower() == 'true'  # 是否获取所有图片
        index = request.args.get('index', None)  # 指定索引（从0开始）

        # 从配置文件读取输出目录
        output_dir = None
        if ACTIVE_CONFIG.exists():
            try:
                with open(ACTIVE_CONFIG, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                    output_dir = Path(config.get('output_dir', ''))
            except:
                pass

        if not output_dir or not output_dir.exists():
            return jsonify({
                "status": "error",
                "message": "输出目录不存在"
            })

        # 根据类型选择目录和文件扩展名
        if image_type == 'color':
            data_dir = output_dir / "Data_Real"
            file_pattern = "*.png"
            type_name = "彩色PNG"
        elif image_type == 'bw':
            data_dir = output_dir / "Data_BW"
            file_pattern = "*.png"
            type_name = "黑白PNG"
        elif image_type == 'bw_clean':
            data_dir = output_dir / "Data_BW_Clean"
            file_pattern = "*.png"
            type_name = "纯净真值图"
            print(f"[DEBUG] bw_clean - data_dir: {data_dir}, exists: {data_dir.exists()}")
        elif image_type == 'exr':
            data_dir = output_dir / "Data_HDR"
            file_pattern = "*.exr"
            type_name = "EXR HDR"
        else:
            return jsonify({
                "status": "error",
                "message": f"未知的图片类型: {image_type}"
            })

        if not data_dir.exists():
            return jsonify({
                "status": "waiting",
                "message": f"等待{type_name}生成...",
                "count": 0,
                "images": []
            })

        # 获取所有文件，按修改时间排序
        files = sorted(data_dir.glob(file_pattern), key=lambda p: p.stat().st_mtime)

        # 调试信息
        if image_type in ['bw_clean']:
            print(f"[DEBUG] {image_type} - 找到 {len(files)} 个文件")
            if files:
                print(f"[DEBUG] {image_type} - 第一个文件: {files[0].name}")
                print(f"[DEBUG] {image_type} - 最后一个文件: {files[-1].name}")

        if not files:
            return jsonify({
                "status": "waiting",
                "message": f"等待{type_name}生成...",
                "count": 0,
                "images": []
            })

        # 如果请求所有图片列表
        if get_all:
            images = []
            for i, file in enumerate(files):
                relative_path = file.relative_to(output_dir)
                images.append({
                    "index": i,
                    "url": f"/outputs/{relative_path.as_posix()}",
                    "filename": file.name
                })

            return jsonify({
                "status": "success",
                "type": image_type,
                "type_name": type_name,
                "count": len(files),
                "images": images
            })

        # 如果指定了索引，返回该索引的图片
        if index is not None:
            try:
                idx = int(index)
                if 0 <= idx < len(files):
                    target_file = files[idx]
                    relative_path = target_file.relative_to(output_dir)
                    image_url = f"/outputs/{relative_path.as_posix()}"

                    return jsonify({
                        "status": "success",
                        "image_url": image_url,
                        "filename": target_file.name,
                        "index": idx,
                        "count": len(files),
                        "type": image_type,
                        "type_name": type_name
                    })
                else:
                    return jsonify({
                        "status": "error",
                        "message": f"索引超出范围: {idx} (共 {len(files)} 张)"
                    })
            except ValueError:
                return jsonify({
                    "status": "error",
                    "message": f"无效的索引: {index}"
                })

        # 默认返回最新的图片
        latest_file = files[-1]
        relative_path = latest_file.relative_to(output_dir)
        image_url = f"/outputs/{relative_path.as_posix()}"

        return jsonify({
            "status": "success",
            "image_url": image_url,
            "filename": latest_file.name,
            "index": len(files) - 1,
            "count": len(files),
            "type": image_type,
            "type_name": type_name
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        })


@app.route('/api/render/stop', methods=['POST'])
def stop_render():
    """停止渲染任务"""
    global render_status

    if not render_status["running"]:
        return jsonify({
            "status": "error",
            "message": "没有正在运行的渲染任务"
        }), 400

    process = render_status.get("process")
    if not process:
        return jsonify({
            "status": "error",
            "message": "无法找到渲染进程"
        }), 500

    try:
        result = terminate_render_process(process, wait_timeout=5)
    except Exception as e:
        render_status["logs"].append(f"\n❌ 停止失败：{e}")
        return jsonify({
            "status": "error",
            "message": f"停止失败：{str(e)}"
        }), 500
    finally:
        render_status["process"] = None

    render_status["running"] = False

    result_messages = {
        "terminated": ("已停止", "渲染任务已停止"),
        "already_stopped": ("进程已结束", "渲染进程已结束"),
        "killed": ("已强制停止", "渲染任务已强制停止"),
        "missing": ("未找到进程", "无法定位到渲染进程")
    }
    status_label, response_message = result_messages.get(result, ("已停止", "渲染任务已停止"))
    render_status["message"] = status_label

    log_suffix = {
        "terminated": "",
        "already_stopped": "（进程已结束）",
        "killed": "（已强制结束）",
        "missing": "（未定位到渲染进程）"
    }.get(result, "")
    render_status["logs"].append(f"\n⚠️ 用户手动停止了渲染{log_suffix}")

    return jsonify({
        "status": "success",
        "message": response_message
    })


if __name__ == '__main__':
    import sys
    import io

    # Fix Windows console encoding for emoji support
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

    print("\n" + "="*70)
    print("🌐 卫星渲染Web控制台 v2.0 - 改进版")
    print("="*70)
    print("📂 配置目录:", CONFIG_DIR)
    print("📂 输出目录:", get_output_dir())
    print("📄 激活配置:", ACTIVE_CONFIG)
    print("="*70)
    print("\n✅ Web服务器启动成功！")
    print("🌐 访问地址: http://localhost:5000")
    print("\n🔥 新功能:")
    print("   • 配置预设管理（保存/加载/删除）")
    print("   • 渲染结果查看器")
    print("   • 参数对比工具")
    print("   • 快速预设（4种）")
    print("\n⚠️  按 Ctrl+C 停止服务器\n")

    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
