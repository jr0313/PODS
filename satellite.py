import bpy
import numpy as np
import random
import os
import pandas as pd
from math import radians
from mathutils import Vector, Euler, Matrix, Quaternion
import time
from bpy_extras.object_utils import world_to_camera_view
import json
from pathlib import Path
import sys
import csv
# 添加当前脚本目录到 sys.path，确保可以导入自定义模块
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))
from material_aging import MaterialAgingSimulator
from pipeline_visualizer import PipelineVisualizer

#RenderCam  main_axis
# ===================================================================
# 🚀 RTX 3070 GPU 强力配置
# ===================================================================
def setup_rtx3070_gpu():
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.get_devices()

    print("\n" + "="*50)
    print("检测到的计算设备:")
    for i, device in enumerate(prefs.devices):
        print(f"  [{i}] {device.name} | 类型: {device.type} | 启用: {device.use}")
    print("="*50 + "\n")

    gpu_enabled = False
    for device in prefs.devices:
        if device.type in ['CUDA', 'OPTIX']:
            device.use = True
            gpu_enabled = True
            print(f"✅ GPU已激活: {device.name} ({device.type})")

    if gpu_enabled:
        prefs.compute_device_type = 'OPTIX'
        bpy.context.scene.cycles.device = 'GPU'
        print("🎉 RTX 3070 GPU模式启用成功！使用OPTIX后端")
        return True
    else:
        bpy.context.scene.cycles.device = 'CPU'
        print("⚠️ 未检测到GPU设备，回退到CPU模式")
        return False
bpy.context.preferences.system.memory_cache_limit = 6144
setup_rtx3070_gpu()

# 单体部件（你想单独做 YOLO 标签的物体）
# ===================================================================
# 🏷️ YOLO 标签配置
# ===================================================================
PANEL_NAME = "panel"   # 帆板物体名（分母）
PART_NAME  = "panel"     # 部件物体名（分子）

# STK CSV 路径
STK_PATHS = {
    "OBS_POS": r"E:\jr\StkData\1.MSX-J2000 Position Velocity.csv",
    "OBS_ATT": r"E:\jr\StkData\1.MSX-Euler Angles.csv",
    "TGT_POS": r"E:\jr\StkData\1.CloudSat-J2000 Position Velocity.csv",
    "TGT_ATT": r"E:\jr\StkData\1.CloudSat-Euler Angles.csv",
}

# SPEED+ CSV 路径（用于固定姿态渲染）
SPEEDPLUS_CSV_PATH = r"E:\Code\speedplusbaseline\speedplusv2\synthetic\train.csv"

# ===================================================================
# 🎛️ 参数配置
# ===================================================================

def load_config_from_file():
    """
    从 render_config.json 加载参数
    配置文件必须存在，否则抛出错误

    设计原则: Single Source of Truth
    - 所有默认值在 web_interface/app_v2.py 的 DEFAULT_CONFIG 中维护
    - satellite.py 只负责读取和验证配置
    - 避免在多处重复定义默认值
    """
    # 使用绝对路径，确保在任何地方运行都能找到配置文件
    config_file = Path(r"E:\Code\blender\render_config.json")

    if not config_file.exists():
        raise FileNotFoundError(
            f"❌ 配置文件不存在: {config_file}\n"
            f"💡 请先运行Web界面 (python web_interface/app_v2.py) 保存配置，\n"
            f"   或手动创建 render_config.json 文件"
        )

    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)

        # 参数验证和修正
        def _safe_float(value, fallback, param_name):
            """确保配置值可转换为float，否则使用回退值。"""
            try:
                if value is None:
                    raise TypeError("value is None")
                return float(value)
            except (TypeError, ValueError):
                print(f"⚠️ {param_name} 配置无效，已回退到 {fallback} (原值: {value})")
                return float(fallback)


        # 打印配置摘要
        print(f"\n✅ 已从配置文件加载参数: {config_file}")
        light_str = config.get('LIGHT_ENERGY') if config.get('LIGHT_ENERGY') else f"{config.get('ENERA', 0)}-{config.get('ENERB', 0)}"
        print(f"   光照: {light_str}, 角度: {config.get('RAD_FU', 0)}°/{config.get('RAD_CE', 0)}°")
        print(f"   FOV: {config.get('FOV', 0)}°, 帧数: {config.get('NUM', 0)}, 起始: {config.get('START', 0)}, 步长: {config.get('STEP', 0)}")
        print(f"   分辨率: {config.get('resolution_x', 0)}x{config.get('resolution_y', 0)}, 采样: {config.get('samples', 0)}")
        print(f"   光晕1: 阈值={config.get('glare1_threshold', 0)}, 混合={config.get('glare1_mix', 0)}, 大小={config.get('glare1_size', 0)}")

        # 色彩管理状态
        if config.get('enable_color_management', True):
            print(f"   色彩管理: ✅ {config.get('view_transform', 'N/A')} - {config.get('look_preset', 'N/A')}, 曝光={config.get('exposure', 0)}")
        else:
            print(f"   色彩管理: ❌ 禁用（使用Blender默认）")

        print(f"   降噪: {'✅' if config.get('enable_denoising', True) else '❌'}")
        print(f"   高对比度: 颜色校正={'✅' if config.get('enable_color_correction', False) else '❌'} | RGB曲线={'✅' if config.get('enable_rgb_curves', False) else '❌'}")
        if config.get('enable_color_correction', False) or config.get('enable_rgb_curves', False):
            print(f"   边缘保护: 腐蚀={config.get('edge_erode_distance', 1)}px, 羽化={config.get('edge_blur_size', 5)}px")
        print(f"   输出: 彩色={'✅' if config.get('enable_color', False) else '❌'} | 黑白={'✅' if config.get('enable_bw', False) else '❌'} | 真值图={'✅' if config.get('enable_bw_clean', False) else '❌'} | EXR={'✅' if config.get('enable_exr', False) else '❌'} | 运动矢量={'✅' if config.get('enable_motion_vector', False) else '❌'} | 法线={'✅' if config.get('enable_normal', False) else '❌'} | 深度={'✅' if config.get('enable_depth', False) else '❌'} | 标签={'✅' if config.get('enable_labels', False) else '❌'} | OBB={'✅' if config.get('enable_obb', False) else '❌'} | 面积={'✅' if config.get('enable_area_ratio', False) else '❌'}\n")
        if config.get("enable_global_bbox", False):
            print(f"   额外标签: ✅ 整体卫星包围盒 (class_id={config.get('global_bbox_class_id', 99)})")
        else:
            print("   额外标签: ❌ 整体卫星包围盒")

        # 检查面积统计配置
        if config.get("enable_area_ratio", False) and not config.get("enable_bw_clean", False):
            print("\n⚠️  警告：启用了面积比例统计，但未启用纯净真值图！")
            print("   💡 建议：请启用 enable_bw_clean=True，否则面积统计将失败")

        return config

    except Exception as e:
        raise RuntimeError(
            f"❌ 配置文件读取失败: {e}\n"
            f"💡 请检查配置文件格式是否正确 (JSON格式)"
        )

# ===================================================================
# 🌍 STK真实轨道 + 姿态渲染类
# ===================================================================
class RealOrbitFOVRender:
    # =============================================================
    # 验证方法（在初始化前执行）
    # =============================================================
    def _validate_config(self, config):
        """验证配置完整性和依赖关系"""
        # 检查必需的配置项
        required_keys = ['output_dir', 'samples', 'view_transform', 'look_preset', 'exposure']
        missing = [key for key in required_keys if key not in config]

        if missing:
            raise ValueError(
                f"❌ 配置缺少必需项:\n" +
                "\n".join(f"  - {key}" for key in missing)
            )

        # 检查配置依赖关系
        errors = []
        warnings = []

        # 面积统计需要纯净真值图
        if config.get("enable_area_ratio") and not config.get("enable_bw_clean"):
            errors.append("面积比例统计需要启用纯净真值图 (enable_bw_clean)")

        # OBB 2D 需要 OBB 3D
        if config.get("enable_obb_2d") and not config.get("enable_obb"):
            errors.append("OBB 2D 投影需要启用 OBB 3D (enable_obb)")

        # 运动矢量通常与运动模糊一起使用
        if config.get("enable_motion_vector") and not config.get("enable_motion_blur"):
            warnings.append("运动矢量通常与运动模糊一起使用")

        # 科学数据导出建议启用 EXR
        if config.get("enable_scientific_export") and not config.get("enable_exr"):
            warnings.append("科学数据导出建议启用 EXR 格式")

        if errors:
            raise ValueError("❌ 配置依赖错误:\n" + "\n".join(f"  - {e}" for e in errors))

        if warnings:
            print("⚠️  配置警告:\n" + "\n".join(f"  - {w}" for w in warnings))

    def _validate_stk_paths(self):
        """验证所有 STK 数据文件路径"""
        missing = []
        for key, path in STK_PATHS.items():
            if not os.path.exists(path):
                missing.append(f"{key}: {path}")

        if missing:
            raise FileNotFoundError(
                "❌ STK 数据文件不存在:\n" +
                "\n".join(f"  - {m}" for m in missing)
            )
        print("✅ STK 数据文件验证通过")

    def _validate_scene_objects(self):
        """验证所有必需的场景对象"""
        required_objects = {
            'main_axis': '卫星主轴',
            'Light': '主光源',
        }

        missing = []
        for obj_name, desc in required_objects.items():
            if obj_name not in bpy.data.objects:
                missing.append(f"{obj_name} ({desc})")

        if missing:
            raise RuntimeError(
                f"❌ 缺少必需的场景对象:\n" +
                "\n".join(f"  - {m}" for m in missing)
            )
        print("✅ 场景对象验证通过")

    def _load_and_validate_csv(self, csv_path, data_type="数据"):
        """统一的CSV加载和验证"""
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"❌ {data_type}文件不存在: {csv_path}")

        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            raise ValueError(f"❌ {data_type}文件读取失败: {e}")

        if df.empty:
            raise ValueError(f"❌ {data_type}文件为空: {csv_path}")

        return df

    def _get_mesh_children(self):
        """获取main_axis的所有MESH子对象（带缓存）"""
        if self._mesh_children_cache is None:
            self._mesh_children_cache = [
                child for child in self.axis.children
                if child.type == 'MESH'
            ]
            if not self._mesh_children_cache:
                print("⚠️ main_axis 下没有 MESH 子对象")
        return self._mesh_children_cache

    @staticmethod
    def _safe_divide(numerator, denominator, default=0):
        """
        安全除法，避免除零错误

        参数:
            numerator: 分子
            denominator: 分母
            default: 分母为零时的默认返回值

        返回:
            numerator / denominator 或 default
        """
        return numerator / denominator if denominator != 0 else default

    # =============================================================
    # 初始化方法
    # =============================================================
    def __init__(self, config):
        # ========== 第一步：验证配置 ==========
        self._validate_config(config)
        self.config = config

        # ========== 第二步：验证 STK 数据路径 ==========
        self._validate_stk_paths()

        # ========== 第三步：验证场景对象 ==========
        self._validate_scene_objects()

        # ========== 第四步：初始化缓存变量 ==========
        self._cached_light_rotation = None  # 光源方向缓存
        self._mesh_children_cache = None    # 网格子对象缓存
        self._camera_projection_cache = {}  # 相机投影矩阵缓存

        # 基础输出目录
        saved_dir = config["output_dir"]
        os.makedirs(saved_dir, exist_ok=True)

        # 输出路径
        self.output_paths = {
            "IMAGES": os.path.join(saved_dir, "Data_Real"),
            "LABELS": os.path.join(saved_dir, "Labels"),
            "LABELS_OBB": os.path.join(saved_dir, "Labels_OBB"),  # 3D OBB 标签
            "EXR": os.path.join(saved_dir, "Data_HDR"),
            "BW": os.path.join(saved_dir, "Data_BW"),
            "BW_CLEAN": os.path.join(saved_dir, "Data_BW_Clean"),  # 纯净真值图
            "MASK": os.path.join(saved_dir, "Data_Mask"),  # 二值掩码（背景黑色，物体纯白）
            "MOTION_VECTOR": os.path.join(saved_dir, "Data_Motion_Vector"),  # 运动矢量（光流真值）
            "NORMAL": os.path.join(saved_dir, "Data_Normal"),  # 表面法线（相机空间）
            "GLARE_ONLY": os.path.join(saved_dir, "Data_Glare_Only"),  # 纯光效图（调试用）
            "DEPTH": os.path.join(saved_dir, "Data_Depth"),  # 深度图
            "CSV": os.path.join(saved_dir, "Labels_CSV"),
        }

        # 基础场景对象
        self.scene  = bpy.data.scenes['Scene']

        # ====== 根据数据源选择/创建相机 ======
        data_source = config.get('data_source', 'STK')

        if data_source == 'SPEEDPLUS':
            # SPEED+模式：使用专用相机 SpeedPlusCam
            camera_name = 'SpeedPlusCam'
            if camera_name not in bpy.data.objects:
                print(f"⚠️ {camera_name} 不存在，正在创建...")
                cam_data = bpy.data.cameras.new(name=camera_name)
                cam_obj = bpy.data.objects.new(camera_name, cam_data)
                self.scene.collection.objects.link(cam_obj)
                print(f"✅ 已创建 {camera_name} 相机（SPEED+专用）")

            self.camera = bpy.data.objects[camera_name]
            print(f"📷 使用SPEED+专用相机: {camera_name}")
        else:
            # STK模式：使用RenderCam
            camera_name = 'RenderCam'
            if camera_name not in bpy.data.objects:
                print(f"⚠️ {camera_name} 不存在，正在创建...")
                cam_data = bpy.data.cameras.new(name=camera_name)
                cam_obj = bpy.data.objects.new(camera_name, cam_data)
                self.scene.collection.objects.link(cam_obj)
                print(f"✅ 已创建 {camera_name} 相机")

            self.camera = bpy.data.objects[camera_name]
            print(f"📷 使用STK相机: {camera_name}")

        self.axis   = bpy.data.objects['main_axis']
        self.light  = bpy.data.objects['Light']

        # ====== 创建/更新卫星几何中心 Empty 作为跟踪目标 ======
        # 计算 main_axis 所有子对象的包围盒几何中心
        bb_center_world = self.compute_axis_children_bbox_center()

        # 如果之前已经有 sat_center 就复用
        empty = bpy.data.objects.get("sat_center")
        if empty is None:
            empty = bpy.data.objects.new("sat_center", None)
            self.scene.collection.objects.link(empty)

        # 放到几何中心的位置
        empty.location = bb_center_world

        # 让空物体跟着 main_axis 刚性运动：设为 main_axis 的子物体
        empty.parent = self.axis
        empty.matrix_parent_inverse = self.axis.matrix_world.inverted()

        self.track_target = empty
        print("✅ 已创建/更新 sat_center Empty 作为跟踪目标（基于 main_axis 子对象）")

        # ====== 设置 RenderCam & Track To 约束 ======
        self.scene.camera = self.camera  # 渲染也用这台相机

        # 清理 RenderCam（确保干净）
        self.camera.parent = None
        for c in list(self.camera.constraints):
            self.camera.constraints.remove(c)
        if self.camera.animation_data:
            self.camera.animation_data_clear()

        # 加一个 Track To：始终盯住 track_target
        track = self.camera.constraints.new(type='TRACK_TO')
        track.target     = self.track_target
        track.track_axis = 'TRACK_NEGATIVE_Z'  # 相机 -Z 指向目标
        track.up_axis    = 'UP_Y'              # Y 轴向上

        print("✅ RenderCam 已添加 Track To 约束，目标：", self.track_target.name)

        # 对象-类别ID映射（从配置文件读取）
        # 🔍 调试：检查原始配置
        raw_mapping = config.get('obj_class_mapping')
        print(f"\n🔍 调试 obj_class_mapping:")
        print(f"   原始值: {raw_mapping}")
        print(f"   类型: {type(raw_mapping)}")
        print(f"   是否为None: {raw_mapping is None}")
        print(f"   是否为空字典: {raw_mapping == {}}")

        self.obj_class_mapping = config.get('obj_class_mapping', {
            'Body': 0,
            'panel': 1,
            'tex_01': 2
        })
        print(f"✅ 对象类别映射: {self.obj_class_mapping}")
        print(f"   映射大小: {len(self.obj_class_mapping)}")

        if not self.obj_class_mapping:
            print(f"⚠️ 警告: obj_class_mapping 为空！OBB标签将无法生成")
        elif len(self.obj_class_mapping) == 3 and 'Body' in self.obj_class_mapping:
            print(f"⚠️ 警告: 使用的是默认的obj_class_mapping，可能与场景不匹配")

        # 全局包围盒和 OBB 配置
        self.enable_global_bbox = self.config.get("enable_global_bbox", False)
        self.global_bbox_class_id = int(self.config.get("global_bbox_class_id", 0))
        self.enable_obb = self.config.get("enable_obb", False)  # OBB 输出开关

        # 统一创建所有输出目录
        for path in self.output_paths.values():
            os.makedirs(path, exist_ok=True)

        # 渲染设置不变
        self.scene.render.engine = 'CYCLES'  # 启用光线追踪渲染引擎
        self.scene.render.image_settings.file_format = 'PNG'
        self.scene.cycles.samples = config["samples"]  # 从配置读取采样数
        self.scene.cycles.device = 'GPU'
        self.scene.cycles.tile_size = 256
        self.scene.render.image_settings.color_mode = 'RGBA'  #? 启用透明背景
        self.scene.render.film_transparent = False  # 关闭透明背景，使用纯黑色背景

        # === AI 降噪器（可配置） ===
        if config.get("enable_denoising", True):
            self.scene.cycles.use_denoising = True
            self.scene.cycles.denoiser = 'OPTIX'  # RTX 3070 GPU 专用降噪器
            print("✅ AI降噪器已启用 (OPTIX)")
        else:
            self.scene.cycles.use_denoising = False
            print("⚠️ AI降噪器已禁用")

        # === 透明阴影（Transparent Shadows）===
        if config.get("enable_transparent_shadows", False):
            self.scene.cycles.use_transparent_shadows = True
            print("✅ 透明阴影已启用（透明材质将投射真实阴影）")
        else:
            self.scene.cycles.use_transparent_shadows = False
            print("⚠️ 透明阴影已禁用（透明材质投射不透明阴影）")

        # === 光程设置（Light Paths）===
        if config.get("enable_light_paths", False):
            # 总反弹次数
            self.scene.cycles.max_bounces = config.get("light_path_max_bounces", 8)
            # 漫反射反弹（卫星表面多为金属，漫反射较少）
            self.scene.cycles.diffuse_bounces = config.get("light_path_diffuse_bounces", 2)
            # 光泽反射反弹（金属表面需要较多）
            self.scene.cycles.glossy_bounces = config.get("light_path_glossy_bounces", 4)
            # 透射反弹（玻璃等透明材质）
            self.scene.cycles.transmission_bounces = config.get("light_path_transmission_bounces", 8)
            # 体积散射反弹（太空环境通常为0）
            self.scene.cycles.volume_bounces = config.get("light_path_volume_bounces", 0)
            # 透明材质反弹
            self.scene.cycles.transparent_max_bounces = config.get("light_path_transparent_bounces", 8)
            print(f"✅ 光程设置已启用: 总反弹={self.scene.cycles.max_bounces}, "
                  f"漫反射={self.scene.cycles.diffuse_bounces}, "
                  f"光泽={self.scene.cycles.glossy_bounces}, "
                  f"透射={self.scene.cycles.transmission_bounces}, "
                  f"体积={self.scene.cycles.volume_bounces}, "
                  f"透明={self.scene.cycles.transparent_max_bounces}")
        else:
            # 使用 Cycles 默认值
            print("⚠️ 光程设置已禁用（使用Cycles默认值）")

        # === 运动模糊（Motion Blur）===
        if config.get("enable_motion_blur", False):
            self.scene.render.use_motion_blur = True
            # 快门时间（相对于帧时间的比例，0.5 = 半帧时间）
            self.scene.render.motion_blur_shutter = config.get("motion_blur_shutter", 0.5)

            # 运动模糊位置（Blender 4.5中此属性已移除，仅保留快门时间设置）
            # 旧版本中的motion_blur_position在4.5中不再可用
            print(f"✅ 运动模糊已启用: 快门={self.scene.render.motion_blur_shutter}")
        else:
            self.scene.render.use_motion_blur = False
            print("⚠️ 运动模糊已禁用")

        # === 运动矢量（Motion Vector Pass）- 用于光流真值 ===
        if config.get("enable_motion_vector", False):
            # 启用View Layer的Vector pass
            view_layer = self.scene.view_layers[0]
            view_layer.use_pass_vector = True
            print("✅ 运动矢量Pass已启用（用于稠密光流真值）")
        else:
            view_layer = self.scene.view_layers[0]
            view_layer.use_pass_vector = False
            print("⚠️ 运动矢量Pass已禁用")

        # === 深度图（Depth Pass）- 用于深度估计和3D重建 ===
        if config.get("enable_depth", False):
            # 启用View Layer的Z（Depth） pass
            view_layer = self.scene.view_layers[0]
            view_layer.use_pass_z = True
            depth_format = config.get("depth_format", "PNG")
            print(f"✅ 深度Pass已启用（格式: {depth_format}，用于深度估计任务）")
        else:
            view_layer = self.scene.view_layers[0]
            view_layer.use_pass_z = False
            print("⚠️ 深度Pass已禁用")

        # === 表面法线（Normal Pass）- 用于位姿估计 ===
        if config.get("enable_normal", False):
            # 启用View Layer的Normal pass
            view_layer = self.scene.view_layers[0]
            view_layer.use_pass_normal = True
            print("✅ 法线Pass已启用（相机空间法线，用于位姿估计任务，可提升精度12%-18%）")
        else:
            view_layer = self.scene.view_layers[0]
            view_layer.use_pass_normal = False
            print("⚠️ 法线Pass已禁用")

        # === 色彩管理：可配置的色彩空间 ===
        if config.get("enable_color_management", True):
            self.scene.view_settings.view_transform = config["view_transform"]

            # Look 预设名称映射（处理不同 Blender 版本的差异）
            look_mapping = {
                # 用户友好名称 -> Blender 内部名称
                "AgX - Punchy": "High Contrast",
                "AgX - High Contrast": "Very High Contrast",
                "AgX - Base Contrast": "Medium Contrast",
                "AgX - Very High Contrast": "Very High Contrast",
                "Punchy": "High Contrast",
                "None": "None",
            }

            # 获取 Look 预设并映射
            look_preset = config["look_preset"]
            mapped_look = look_mapping.get(look_preset, look_preset)

            try:
                self.scene.view_settings.look = mapped_look
                print(f"✅ 色彩管理: {config['view_transform']} - {mapped_look}")
            except TypeError as e:
                print(f"⚠️ Look 预设 '{mapped_look}' 不被支持，使用 'None'")
                print(f"   可用的 Look: None, High Contrast, Medium Contrast, Low Contrast")
                self.scene.view_settings.look = "None"

            # === 场景曝光：在色彩管理阶段应用（分开控制） ===
            scene_exposure = config.get("SCENE_EXPOSURE", 0.0)
            self.scene.view_settings.exposure = scene_exposure
            compositor_exposure = config["exposure"]  # 保存合成器曝光值，稍后在合成器中使用

            if scene_exposure != 0.0:
                print(f"✅ 场景曝光: {scene_exposure} (在色彩管理阶段应用，影响光效计算)")
            if compositor_exposure != 0.0:
                print(f"✅ 合成器曝光: {compositor_exposure} (在光效计算后应用)")
        else:
            print("⚠️ 色彩管理已禁用，使用Blender默认设置")
            compositor_exposure = config.get("exposure", 0.0)  # 即使禁用色彩管理，合成器曝光仍然可用

        # === 深空纯黑背景 ===
        if self.scene.world is None:
            self.scene.world = bpy.data.worlds.new("World")
        self.scene.world.use_nodes = True

        # 清理 World 节点树，确保只有纯黑背景
        world_tree = self.scene.world.node_tree
        world_tree.nodes.clear()

        # 重新创建纯黑背景节点
        bg_node = world_tree.nodes.new('ShaderNodeBackground')
        bg_node.inputs['Color'].default_value = (0.0, 0.0, 0.0, 1.0)  # 纯黑色
        bg_node.inputs['Strength'].default_value = 0.0  # 强度为0

        output_node = world_tree.nodes.new('ShaderNodeOutputWorld')
        world_tree.links.new(bg_node.outputs['Background'], output_node.inputs['Surface'])

        # === 并行分支策略：光学特效仿真（Compositor合成器节点）===
        self.scene.use_nodes = True  # 启用合成器节点
        comp_tree = self.scene.node_tree
        comp_nodes = comp_tree.nodes
        comp_links = comp_tree.links

        # 清理现有合成器节点
        comp_nodes.clear()

        # ========== 渲染流程可视化节点（如果启用）==========
        visualization_outputs = {}
        if config.get("enable_pipeline_visualization", False):
            # 创建调试输出目录
            debug_dir = os.path.join(saved_dir, "Debug_Pipeline")
            os.makedirs(debug_dir, exist_ok=True)

            # 定义各阶段输出节点
            stages = {
                "raw_render": ("01_raw_render_", (2200, 800)),
                "blur_pre_glare": ("02_blur_pre_glare_", (2200, 600)),
                "glare_effect": ("04_glare_effect_", (2200, 200)),
                "with_glare": ("05_with_glare_", (2200, 0)),
                "contrast": ("07_contrast_", (2200, -200)),
                "lens_flare": ("08_lens_flare_", (2200, -400)),
                "chromatic": ("09_chromatic_", (2200, -600)),
                "before_noise": ("10_before_noise_", (2200, -800)),
                "final": ("11_final_", (2200, -1000)),
            }

            for stage_name, (file_prefix, location) in stages.items():
                file_output = comp_nodes.new('CompositorNodeOutputFile')
                file_output.location = location
                file_output.label = f"调试: {stage_name}"
                file_output.base_path = debug_dir

                # 配置格式
                file_output.format.file_format = 'PNG'
                file_output.format.color_mode = 'RGB'
                file_output.format.color_depth = '8'
                file_output.format.compression = 15

                # 配置文件槽
                if len(file_output.file_slots) > 0:
                    slot = file_output.file_slots[0]
                else:
                    slot = file_output.file_slots.new(stage_name)

                slot.path = file_prefix
                slot.use_node_format = True

                visualization_outputs[stage_name] = file_output

            print(f"  ✓ 已创建 {len(visualization_outputs)} 个可视化输出节点")

        # ========== 主路：原始清晰图像 (image_sharp) ==========
        render_layers = comp_nodes.new('CompositorNodeRLayers')
        render_layers.location = (0, 0)
        render_layers.label = "原始渲染 (主路)"

        # 保存原始清晰输出（主路）
        image_sharp = render_layers.outputs['Image']

        # 连接可视化：原始渲染
        if "raw_render" in visualization_outputs:
            comp_links.new(image_sharp, visualization_outputs["raw_render"].inputs[0])

        # ========== File Output 节点：保存纯净真值图到 Data_BW_Clean ==========
        # 仅在启用时创建
        if config.get("enable_bw_clean", False):
            file_output = comp_nodes.new('CompositorNodeOutputFile')
            file_output.location = (300, 300)
            file_output.label = "纯净真值图输出"
            file_output.base_path = self.output_paths["BW_CLEAN"]

            # 配置节点格式
            file_output.format.file_format = 'PNG'
            file_output.format.color_mode = 'BW'  # 黑白模式
            file_output.format.color_depth = '8'
            file_output.format.compression = 15  # PNG 压缩

            # 修改默认插槽（不要清空，直接修改第一个插槽）
            if len(file_output.file_slots) > 0:
                slot = file_output.file_slots[0]
            else:
                slot = file_output.file_slots.new("Image")

            slot.path = "clean_"  # 文件名前缀：clean_####.png
            slot.use_node_format = True  # 使用节点格式设置

            # 连接原始图像到 File Output（纯净真值图）
            comp_links.new(image_sharp, file_output.inputs[0])
            print(f"✅ File Output 节点: 纯净真值图 -> {self.output_paths['BW_CLEAN']}/clean_####.png")
        else:
            print("⚠️ 纯净真值图输出: 已禁用")

        # ========== 运动矢量输出（Motion Vector Pass）==========
        if config.get("enable_motion_vector", False):
            file_output_vector = comp_nodes.new('CompositorNodeOutputFile')
            file_output_vector.location = (300, 500)
            file_output_vector.label = "运动矢量输出"
            file_output_vector.base_path = self.output_paths["MOTION_VECTOR"]

            # 配置节点格式（使用OpenEXR保存浮点数据）
            file_output_vector.format.file_format = 'OPEN_EXR'
            file_output_vector.format.color_mode = 'RGB'  # Vector是2通道，但存储为RGB
            file_output_vector.format.color_depth = '32'  # 32位浮点精度
            file_output_vector.format.exr_codec = 'ZIP'  # ZIP压缩

            # 修改默认插槽
            if len(file_output_vector.file_slots) > 0:
                slot_vector = file_output_vector.file_slots[0]
            else:
                slot_vector = file_output_vector.file_slots.new("Vector")

            slot_vector.path = "motion_"  # 文件名前缀：motion_####.exr
            slot_vector.use_node_format = True

            # 连接运动矢量到 File Output
            comp_links.new(render_layers.outputs['Vector'], file_output_vector.inputs[0])
            print(f"✅ File Output 节点: 运动矢量 -> {self.output_paths['MOTION_VECTOR']}/motion_####.exr")
        else:
            print("⚠️ 运动矢量输出: 已禁用")

        # ========== 表面法线输出（Normal Pass）==========
        if config.get("enable_normal", False):
            file_output_normal = comp_nodes.new('CompositorNodeOutputFile')
            file_output_normal.location = (300, 400)
            file_output_normal.label = "表面法线输出"
            file_output_normal.base_path = self.output_paths["NORMAL"]

            # 配置节点格式（使用OpenEXR保存浮点数据）
            file_output_normal.format.file_format = 'OPEN_EXR'
            file_output_normal.format.color_mode = 'RGB'  # 法线是3通道 (Nx, Ny, Nz)
            file_output_normal.format.color_depth = '32'  # 32位浮点精度
            file_output_normal.format.exr_codec = 'ZIP'  # ZIP压缩

            # 修改默认插槽
            if len(file_output_normal.file_slots) > 0:
                slot_normal = file_output_normal.file_slots[0]
            else:
                slot_normal = file_output_normal.file_slots.new("Normal")

            slot_normal.path = "normal_"  # 文件名前缀：normal_####.exr
            slot_normal.use_node_format = True

            # 连接表面法线到 File Output
            comp_links.new(render_layers.outputs['Normal'], file_output_normal.inputs[0])
            print(f"✅ File Output 节点: 表面法线 -> {self.output_paths['NORMAL']}/normal_####.exr")
        else:
            print("⚠️ 表面法线输出: 已禁用")

        # ========== 深度图输出（Depth Pass）==========
        if config.get("enable_depth", False):
            depth_format = config.get("depth_format", "PNG")  # PNG 或 EXR
            depth_normalize = config.get("depth_normalize", True)  # 是否归一化

            # 创建深度输出节点
            file_output_depth = comp_nodes.new('CompositorNodeOutputFile')
            file_output_depth.location = (300, 700)
            file_output_depth.label = "深度图输出"
            file_output_depth.base_path = self.output_paths["DEPTH"]

            if depth_format.upper() == "EXR":
                # EXR格式：保存原始深度值（米为单位）
                file_output_depth.format.file_format = 'OPEN_EXR'
                file_output_depth.format.color_mode = 'BW'  # 单通道
                file_output_depth.format.color_depth = '32'  # 32位浮点
                file_output_depth.format.exr_codec = 'ZIP'
                file_prefix = "depth_raw_"
                depth_output = render_layers.outputs['Depth']
                print(f"✅ 深度图格式: EXR (原始深度值, 浮点32位)")
            else:
                # PNG格式：归一化到0-255或0-65535
                file_output_depth.format.file_format = 'PNG'
                file_output_depth.format.color_mode = 'BW'
                file_output_depth.format.color_depth = '16'  # 16位精度更高
                file_output_depth.format.compression = 15

                if depth_normalize:
                    # 创建归一化节点链：Depth -> Normalize -> Map Range
                    normalize_node = comp_nodes.new('CompositorNodeNormalize')
                    normalize_node.location = (300, 650)
                    normalize_node.label = "深度归一化"
                    comp_links.new(render_layers.outputs['Depth'], normalize_node.inputs[0])
                    depth_output = normalize_node.outputs[0]
                    file_prefix = "depth_norm_"
                    print(f"✅ 深度图格式: PNG-16bit (归一化 0-65535)")
                else:
                    # 使用Map Value节点手动映射（需要设置最大深度）
                    max_depth = config.get("depth_max_distance", 1000.0)  # 默认1000米
                    map_value = comp_nodes.new('CompositorNodeMapValue')
                    map_value.location = (300, 650)
                    map_value.label = f"深度映射 (0-{max_depth}m)"
                    map_value.size = [1.0 / max_depth]  # 归一化到[0,1]
                    map_value.use_min = True
                    map_value.min = [0.0]
                    map_value.use_max = True
                    map_value.max = [1.0]
                    comp_links.new(render_layers.outputs['Depth'], map_value.inputs[0])
                    depth_output = map_value.outputs[0]
                    file_prefix = f"depth_{int(max_depth)}m_"
                    print(f"✅ 深度图格式: PNG-16bit (映射 0-{max_depth}m -> 0-65535)")

            # 配置文件槽
            if len(file_output_depth.file_slots) > 0:
                slot_depth = file_output_depth.file_slots[0]
            else:
                slot_depth = file_output_depth.file_slots.new("Depth")

            slot_depth.path = file_prefix
            slot_depth.use_node_format = True

            # 连接深度图到 File Output
            comp_links.new(depth_output, file_output_depth.inputs[0])
            print(f"✅ File Output 节点: 深度图 -> {self.output_paths['DEPTH']}/{file_prefix}####.{depth_format.lower()}")
        else:
            print("⚠️ 深度图输出: 已禁用")

        # ========== 特效分支：前置模糊 + 光效提取 ==========
        x_offset = 300
        y_offset = -200

        blur_size_pixels = int(config.get("blur_size_pre_glare", 6))
        blur_size_pixels = max(0, blur_size_pixels)  # 允许0（不模糊）
        mix_strength = float(config.get("glare_mix_strength", 1.0))
        mix_strength = max(0.0, min(1.0, mix_strength))
        ramp_shadow = float(config.get("glare_ramp_shadow_position", 0.15))
        ramp_highlight = float(config.get("glare_ramp_highlight_position", 0.85))
        ramp_shadow = max(0.0, min(1.0, ramp_shadow))
        ramp_highlight = max(ramp_shadow + 0.001, min(1.0, ramp_highlight))

        # 1. 前置模糊节点（融合帆板细节）
        if blur_size_pixels > 0:
            # 创建模糊节点
            blur_node = comp_nodes.new('CompositorNodeBlur')
            blur_node.location = (x_offset, y_offset)
            blur_node.label = f"前置模糊 ({blur_size_pixels}px)"
            blur_node.size_x = blur_size_pixels  # 可调像素模糊
            blur_node.size_y = blur_size_pixels
            blur_node.filter_type = 'GAUSS'  # 高斯模糊
            comp_links.new(image_sharp, blur_node.inputs['Image'])
            blur_output = blur_node.outputs['Image']
            x_offset += 300
            print(f"✅ 前置模糊: {blur_size_pixels}px 高斯模糊 (融合帆板细节)")

            # 连接可视化：前置模糊
            if "blur_pre_glare" in visualization_outputs:
                comp_links.new(blur_output, visualization_outputs["blur_pre_glare"].inputs[0])
        else:
            # 不模糊，直接使用原图
            blur_output = image_sharp
            # 模糊关闭时，也要连接可视化输出
            if "blur_pre_glare" in visualization_outputs:
                comp_links.new(blur_output, visualization_outputs["blur_pre_glare"].inputs[0])
            print(f"⚠️ 前置模糊: 已禁用 (blur_size_pre_glare=0)")

        # 保存模糊图输出（用于后续创建带光效的模糊图）
        # blur_output 现在可能是原图（不模糊）或模糊图

        # ========== 处理雾化光效 ==========
        # 记录启用的光效输出
        glare_outputs = []

        # 星芒功能已移除
        self.glare2_node = None
        image_with_streaks = image_sharp  # 没有星芒，直接用清晰图

        # 3. Glare 2: 雾化泛光（FOG_GLOW）- Mix=0.0 只输出纯光效
        if config.get("enable_glare1", True):  # 新增开关，默认启用
            # 3.1 提取亮度（RGB转灰度）
            rgb_to_bw_glare = comp_nodes.new('CompositorNodeRGBToBW')
            rgb_to_bw_glare.location = (x_offset, y_offset - 150)
            rgb_to_bw_glare.label = "提取亮度（雾化用）"
            comp_links.new(blur_output, rgb_to_bw_glare.inputs['Image'])
            x_offset += 200

            # 3.2 ColorRamp预处理：把最亮的部分映射到高亮度区域
            # 这样可以确保即使图像整体较暗，最亮的部分也能产生光晕
            glare_remap_shadow = config.get("glare1_remap_shadow", 0.7)  # 暗部截断点（默认0.7，低于此值的全部变黑）
            glare_remap_highlight = config.get("glare1_remap_highlight", 0.85)  # 亮部起始点（默认0.85，高于此值的映射到0.9-1.0）

            color_ramp_glare = comp_nodes.new('CompositorNodeValToRGB')
            color_ramp_glare.location = (x_offset, y_offset - 150)
            color_ramp_glare.label = "亮度重映射（确保光晕）"
            ramp_glare = color_ramp_glare.color_ramp

            # 清除多余的控制点
            while len(ramp_glare.elements) > 2:
                ramp_glare.elements.remove(ramp_glare.elements[-1])

            # 设置映射曲线：
            # 输入 < glare_remap_shadow (0.7) → 输出 0.0 (全黑，不发光)
            # 输入 > glare_remap_highlight (0.85) → 输出 1.0 (纯白，强烈发光)
            ramp_glare.elements[0].position = glare_remap_shadow
            ramp_glare.elements[0].color = (0.0, 0.0, 0.0, 1.0)
            ramp_glare.elements[1].position = glare_remap_highlight
            ramp_glare.elements[1].color = (1.0, 1.0, 1.0, 1.0)

            comp_links.new(rgb_to_bw_glare.outputs['Val'], color_ramp_glare.inputs['Fac'])
            x_offset += 200

            # 3.3 将重映射的亮度应用回原图（保留颜色信息）
            mix_remap = comp_nodes.new('CompositorNodeMixRGB')
            mix_remap.location = (x_offset, y_offset - 150)
            mix_remap.label = "应用亮度重映射"
            mix_remap.blend_type = 'MULTIPLY'
            mix_remap.inputs['Fac'].default_value = 1.0
            comp_links.new(blur_output, mix_remap.inputs[1])  # 原图（保留颜色）
            comp_links.new(color_ramp_glare.outputs['Image'], mix_remap.inputs[2])  # 重映射的亮度遮罩
            x_offset += 200

            # 3.4 Glare节点（使用重映射后的图像）
            glare_fog = comp_nodes.new('CompositorNodeGlare')
            glare_fog.location = (x_offset, y_offset - 150)
            glare_fog.label = "雾化光效 (纯光效输出)"
            glare_fog.glare_type = 'FOG_GLOW'

            # 从配置参数设置光晕特效
            threshold_raw = config.get("glare1_threshold", 0.8)  # 降低默认阈值到0.8（因为已经重映射）
            glare_fog.threshold = min(1.0, max(0.0, threshold_raw))
            glare_fog.mix = 0.0  # 纯光效输出（设为0.0以获得纯光效）
            glare_fog.size = config.get("glare1_size", 4)
            glare_fog.quality = 'HIGH'
            comp_links.new(mix_remap.outputs['Image'], glare_fog.inputs['Image'])  # 使用重映射后的图
            glare_outputs.append(glare_fog.outputs['Image'])
            x_offset += 300
            print(f"✅ 光效2 (雾化): 阈值={glare_fog.threshold:.2f}, Mix=0.0 (纯光效), 大小={glare_fog.size}")
            print(f"   亮度重映射: 暗部截断={glare_remap_shadow:.2f}, 亮部起始={glare_remap_highlight:.2f}")

            # 连接可视化：纯光效
            if "glare_effect" in visualization_outputs:
                comp_links.new(glare_fog.outputs['Image'], visualization_outputs["glare_effect"].inputs[0])
        else:
            print("❌ 光效2 (雾化): 禁用")

        # 4. 合并所有光效
        if len(glare_outputs) == 0:
            # 没有任何光效
            final_output = image_sharp
            effect_output = None
            print("✅ 最终输出: 清晰图（无光效）")

            # 无光效时，也要连接可视化输出
            if "with_glare" in visualization_outputs:
                comp_links.new(final_output, visualization_outputs["with_glare"].inputs[0])
        elif len(glare_outputs) == 1:
            # 只有一个光效（雾化）
            effect_output = glare_outputs[0]
            # 叠加到清晰图
            mix_single = comp_nodes.new('CompositorNodeMixRGB')
            mix_single.location = (x_offset, y_offset)
            mix_single.label = "叠加单一光效"
            mix_single.blend_type = 'ADD'
            mix_single.inputs['Fac'].default_value = mix_strength  # 使用配置的混合强度
            comp_links.new(image_sharp, mix_single.inputs[1])
            comp_links.new(effect_output, mix_single.inputs[2])
            final_output = mix_single.outputs['Image']
            x_offset += 300
            print(f"✅ 最终输出: 清晰图 + 单一光效 (混合强度={mix_strength:.2f})")

            # 连接可视化：叠加光效
            if "with_glare" in visualization_outputs:
                comp_links.new(final_output, visualization_outputs["with_glare"].inputs[0])
        else:
            # 有多个光效，先合并光效
            mix_effects = comp_nodes.new('CompositorNodeMixRGB')
            mix_effects.location = (x_offset, y_offset - 100)
            mix_effects.label = "合并所有光效"
            mix_effects.blend_type = 'ADD'
            mix_effects.inputs['Fac'].default_value = 1.0
            comp_links.new(glare_outputs[0], mix_effects.inputs[1])  # 光效1
            comp_links.new(glare_outputs[1], mix_effects.inputs[2])  # 光效2
            effect_output = mix_effects.outputs['Image']
            x_offset += 300

            # 再叠加到清晰图
            mix_final = comp_nodes.new('CompositorNodeMixRGB')
            mix_final.location = (x_offset, y_offset)
            mix_final.label = "叠加合并光效到清晰图"
            mix_final.blend_type = 'ADD'
            mix_final.inputs['Fac'].default_value = mix_strength  # 使用配置的混合强度
            comp_links.new(image_sharp, mix_final.inputs[1])
            comp_links.new(effect_output, mix_final.inputs[2])
            final_output = mix_final.outputs['Image']
            x_offset += 300
            print(f"✅ 最终输出: 清晰图 + 多个光效 (混合强度={mix_strength:.2f})")

        # ========== 在合成器中应用曝光（光效之后）==========
        if compositor_exposure != 0.0:
            exposure_node = comp_nodes.new('CompositorNodeExposure')
            exposure_node.location = (x_offset, y_offset)
            exposure_node.label = "曝光调整（光效后）"
            exposure_node.inputs['Exposure'].default_value = compositor_exposure
            comp_links.new(final_output, exposure_node.inputs['Image'])
            final_output = exposure_node.outputs['Image']
            x_offset += 300
            print(f"✅ 曝光调整: {compositor_exposure} (应用在光效之后)")

        # ========== 输出纯光效图（调试用）==========
        if effect_output is not None:
            file_output_glare_debug = comp_nodes.new('CompositorNodeOutputFile')
            file_output_glare_debug.location = (x_offset, y_offset - 400)
            file_output_glare_debug.label = "纯光效输出（调试）"
            file_output_glare_debug.base_path = self.output_paths["GLARE_ONLY"]

            # 配置节点格式
            file_output_glare_debug.format.file_format = 'PNG'
            file_output_glare_debug.format.color_mode = 'BW'
            file_output_glare_debug.format.color_depth = '16'  # 16bit 保留更多细节
            file_output_glare_debug.format.compression = 15

            # 使用默认插槽
            if len(file_output_glare_debug.file_slots) > 0:
                slot_glare_debug = file_output_glare_debug.file_slots[0]
            else:
                slot_glare_debug = file_output_glare_debug.file_slots.new("glare_only")

            slot_glare_debug.path = "glare_only_"  # 文件名前缀
            slot_glare_debug.use_node_format = True

            # 连接纯光效
            comp_links.new(effect_output, file_output_glare_debug.inputs[0])
            print(f"✅ File Output 节点: 纯光效（调试） -> Data_Glare_Only/glare_only_####.png")

        # ========== 使用 final_output（已包含所有光效）作为主输出 ==========
        # final_output 已经包含了清晰图 + 雾化光效
        if config.get("enable_glare1", True):
            # 有光效：使用 final_output
            current_output = final_output
            print(f"✅ 当前输出: final_output（包含清晰图+雾化）")
        else:
            # 没有光效，直接使用清晰图
            current_output = image_sharp
            print("⚠️ 没有光效，直接使用清晰图输出")

        # ========== ColorRamp 压制：应用在纯净图+光效之后 ==========
        # 压黑提亮，仅保留最亮的部分（仅当有光效时执行）
        if config.get("enable_glare1", True) and config.get("enable_glare_colorramp", True):
            rgb_to_bw = comp_nodes.new('CompositorNodeRGBToBW')
            rgb_to_bw.location = (x_offset, y_offset + 100)
            rgb_to_bw.label = "亮度提取"
            comp_links.new(current_output, rgb_to_bw.inputs['Image'])
            x_offset += 200

            color_ramp = comp_nodes.new('CompositorNodeValToRGB')
            color_ramp.location = (x_offset, y_offset + 100)
            color_ramp.label = "ColorRamp 压制"
            ramp = color_ramp.color_ramp
            while len(ramp.elements) > 2:
                ramp.elements.remove(ramp.elements[-1])
            ramp.elements[0].position = ramp_shadow
            ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
            ramp.elements[1].position = ramp_highlight
            ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
            comp_links.new(rgb_to_bw.outputs['Val'], color_ramp.inputs['Fac'])
            x_offset += 200

            mix_ramp = comp_nodes.new('CompositorNodeMixRGB')
            mix_ramp.location = (x_offset, y_offset + 100)
            mix_ramp.label = "应用 ColorRamp 遮罩"
            mix_ramp.blend_type = 'MULTIPLY'
            mix_ramp.inputs['Fac'].default_value = 1.0
            comp_links.new(current_output, mix_ramp.inputs[1])
            comp_links.new(color_ramp.outputs['Image'], mix_ramp.inputs[2])
            current_output = mix_ramp.outputs['Image']
            x_offset += 300
            print(f"✅ ColorRamp 压制（应用在纯净图+光效后）: shadow={ramp_shadow:.2f}, highlight={ramp_highlight:.2f}")
        elif config.get("enable_glare1", True):
            print(f"⚠️ ColorRamp 已禁用，直接使用纯净图+光效")

        # ========== 高对比度（Crush Blacks）+ Alpha遮罩边缘保护 ==========
        # 1. 颜色校正节点（Lift/Gamma/Gain）+ Alpha遮罩
        if config.get("enable_color_correction", False):
            # 1.1 提取Alpha通道（物体遮罩）
            alpha_node = comp_nodes.new('CompositorNodeSepRGBA')
            alpha_node.location = (x_offset, y_offset - 100)
            alpha_node.label = "提取Alpha遮罩"
            comp_links.new(current_output, alpha_node.inputs['Image'])

            # 1.2 腐蚀Alpha遮罩（向内收缩边缘，避免处理边缘像素）
            erode_distance = abs(config.get("edge_erode_distance", 1))  # 从配置读取，默认1像素
            erode_node = comp_nodes.new('CompositorNodeDilateErode')
            erode_node.location = (x_offset + 200, y_offset - 100)
            erode_node.label = f"边缘保护（腐蚀{erode_distance}px）"
            erode_node.distance = -erode_distance  # 负数=腐蚀，向内收缩
            comp_links.new(alpha_node.outputs['A'], erode_node.inputs['Mask'])

            # 1.3 羽化遮罩（模糊处理，实现柔和过渡）
            blur_size = max(0, int(config.get("edge_blur_size", 5)))  # 从配置读取，默认5像素
            blur_mask = comp_nodes.new('CompositorNodeBlur')
            blur_mask.location = (x_offset + 400, y_offset - 100)
            blur_mask.label = f"遮罩羽化（{blur_size}px模糊）"
            blur_mask.size_x = blur_size  # 羽化范围
            blur_mask.size_y = blur_size
            blur_mask.filter_type = 'GAUSS'  # 高斯模糊
            comp_links.new(erode_node.outputs['Mask'], blur_mask.inputs['Image'])

            # 1.4 颜色校正节点
            color_correct = comp_nodes.new('CompositorNodeColorCorrection')
            color_correct.location = (x_offset + 600, y_offset + 100)
            color_correct.label = "颜色校正（仅内部）"

            # Lift（暗部偏移，负数=压暗）
            color_correct.master_lift = config["contrast_lift"]
            # Gamma（中间调，>1提亮）
            color_correct.master_gamma = config["contrast_gamma"]
            # Gain（高光提亮，>1更亮）
            color_correct.master_gain = config["contrast_gain"]

            comp_links.new(current_output, color_correct.inputs['Image'])

            # 1.5 使用羽化遮罩混合（柔和过渡，无突兀黑色块）
            mix_mask = comp_nodes.new('CompositorNodeMixRGB')
            mix_mask.location = (x_offset + 800, y_offset + 100)
            mix_mask.label = "应用羽化遮罩（柔和过渡）"
            mix_mask.blend_type = 'MIX'
            comp_links.new(blur_mask.outputs['Image'], mix_mask.inputs['Fac'])  # 使用羽化后的遮罩
            comp_links.new(current_output, mix_mask.inputs[1])  # 原图（边缘）
            comp_links.new(color_correct.outputs['Image'], mix_mask.inputs[2])  # 对比度增强后（内部）

            current_output = mix_mask.outputs['Image']
            x_offset += 1000

            print(f"✅ 颜色校正（带羽化遮罩）: Lift={config['contrast_lift']:.2f}, Gamma={config['contrast_gamma']:.2f}, Gain={config['contrast_gain']:.2f}, 腐蚀={erode_distance}px, 羽化={blur_size}px")

            # 连接可视化：对比度增强
            if "contrast" in visualization_outputs:
                comp_links.new(current_output, visualization_outputs["contrast"].inputs[0])

        # 2. RGB曲线（S曲线对比度增强）+ Alpha遮罩
        if config.get("enable_rgb_curves", False):
            # 2.1 如果颜色校正未启用，需要先提取Alpha遮罩并羽化
            if not config.get("enable_color_correction", False):
                # 提取Alpha通道
                alpha_node = comp_nodes.new('CompositorNodeSepRGBA')
                alpha_node.location = (x_offset, y_offset - 100)
                alpha_node.label = "提取Alpha遮罩"
                comp_links.new(current_output, alpha_node.inputs['Image'])

                # 腐蚀Alpha遮罩（从配置读取参数）
                erode_distance = abs(config.get("edge_erode_distance", 1))
                erode_node = comp_nodes.new('CompositorNodeDilateErode')
                erode_node.location = (x_offset + 200, y_offset - 100)
                erode_node.label = f"边缘保护（腐蚀{erode_distance}px）"
                erode_node.distance = -erode_distance
                comp_links.new(alpha_node.outputs['A'], erode_node.inputs['Mask'])

                # 羽化遮罩（从配置读取参数）
                blur_size = max(0, int(config.get("edge_blur_size", 5)))
                blur_mask = comp_nodes.new('CompositorNodeBlur')
                blur_mask.location = (x_offset + 400, y_offset - 100)
                blur_mask.label = f"遮罩羽化（{blur_size}px模糊）"
                blur_mask.size_x = blur_size
                blur_mask.size_y = blur_size
                blur_mask.filter_type = 'GAUSS'
                comp_links.new(erode_node.outputs['Mask'], blur_mask.inputs['Image'])

            # 2.2 RGB曲线节点
            rgb_curve = comp_nodes.new('CompositorNodeCurveRGB')
            rgb_curve.location = (x_offset + 600, y_offset + 100)
            rgb_curve.label = "RGB曲线（仅内部）"

            # 访问C通道（Combined，整体亮度曲线）
            curve = rgb_curve.mapping.curves[3]

            # 清除默认点（保留第一个和最后一个）
            while len(curve.points) > 2:
                curve.points.remove(curve.points[1])

            # 设置黑场和白场（默认值）
            curve.points[0].location = (0.0, 0.0)
            curve.points[-1].location = (1.0, 1.0)

            # 添加暗部控制点（压暗阴影，实现纯黑）
            shadow_point = curve.points.new(config["curve_shadow_input"], config["curve_shadow_output"])

            # 添加亮部控制点（提亮高光，实现极亮）
            highlight_point = curve.points.new(config["curve_highlight_input"], config["curve_highlight_output"])

            # 更新曲线
            rgb_curve.mapping.update()

            comp_links.new(current_output, rgb_curve.inputs['Image'])

            # 2.3 使用羽化遮罩混合（柔和过渡，无突兀黑色块）
            mix_curve = comp_nodes.new('CompositorNodeMixRGB')
            mix_curve.location = (x_offset + 800, y_offset + 100)
            mix_curve.label = "应用羽化遮罩（柔和过渡）"
            mix_curve.blend_type = 'MIX'
            comp_links.new(blur_mask.outputs['Image'], mix_curve.inputs['Fac'])  # 使用羽化后的遮罩
            comp_links.new(current_output, mix_curve.inputs[1])  # 原图（边缘）
            comp_links.new(rgb_curve.outputs['Image'], mix_curve.inputs[2])  # RGB曲线后（内部）

            current_output = mix_curve.outputs['Image']
            x_offset += 1000

            print(f"✅ RGB曲线（带羽化遮罩）: 暗部({config['curve_shadow_input']:.2f}→{config['curve_shadow_output']:.2f}), 亮部({config['curve_highlight_input']:.2f}→{config['curve_highlight_output']:.2f}), 腐蚀={erode_distance}px, 羽化={blur_size}px")

            # RGB曲线启用时，也连接contrast可视化输出
            if "contrast" in visualization_outputs:
                comp_links.new(current_output, visualization_outputs["contrast"].inputs[0])

        # 如果对比度增强和RGB曲线都未启用，也要连接contrast可视化输出
        if not config.get("enable_color_correction", False) and not config.get("enable_rgb_curves", False):
            if "contrast" in visualization_outputs:
                comp_links.new(current_output, visualization_outputs["contrast"].inputs[0])

        # ========== 镜头光晕效果（Lens Flare）==========
        if config.get("enable_lens_flare", False):
            # 1. 提取高亮区域（用于生成光晕）
            rgb_to_bw_flare = comp_nodes.new('CompositorNodeRGBToBW')
            rgb_to_bw_flare.location = (x_offset, y_offset - 200)
            rgb_to_bw_flare.label = "亮度提取（光晕用）"
            comp_links.new(current_output, rgb_to_bw_flare.inputs['Image'])

            # 2. 阈值截断（只保留最亮的部分）
            flare_threshold = config.get("lens_flare_threshold", 0.9)
            color_ramp_flare = comp_nodes.new('CompositorNodeValToRGB')
            color_ramp_flare.location = (x_offset + 200, y_offset - 200)
            color_ramp_flare.label = f"光晕阈值（>{flare_threshold}）"
            ramp_flare = color_ramp_flare.color_ramp
            while len(ramp_flare.elements) > 2:
                ramp_flare.elements.remove(ramp_flare.elements[-1])
            ramp_flare.elements[0].position = flare_threshold
            ramp_flare.elements[0].color = (0.0, 0.0, 0.0, 1.0)
            ramp_flare.elements[1].position = 1.0
            ramp_flare.elements[1].color = (1.0, 1.0, 1.0, 1.0)
            comp_links.new(rgb_to_bw_flare.outputs['Val'], color_ramp_flare.inputs['Fac'])

            # 3. 应用遮罩到原图
            mix_flare_mask = comp_nodes.new('CompositorNodeMixRGB')
            mix_flare_mask.location = (x_offset + 400, y_offset - 200)
            mix_flare_mask.label = "应用光晕遮罩"
            mix_flare_mask.blend_type = 'MULTIPLY'
            mix_flare_mask.inputs['Fac'].default_value = 1.0
            comp_links.new(current_output, mix_flare_mask.inputs[1])
            comp_links.new(color_ramp_flare.outputs['Image'], mix_flare_mask.inputs[2])

            # 4. 使用 Glare 节点生成镜头光晕（GHOSTS 模式）
            lens_flare_node = comp_nodes.new('CompositorNodeGlare')
            lens_flare_node.location = (x_offset + 600, y_offset - 200)
            lens_flare_node.label = "镜头光晕（鬼影）"
            lens_flare_node.glare_type = 'GHOSTS'
            lens_flare_node.threshold = 0.0  # 已经通过 ColorRamp 截断
            lens_flare_node.mix = 0.0  # 输出纯光晕
            lens_flare_node.iterations = config.get("lens_flare_ghosts", 4)
            lens_flare_node.color_modulation = config.get("lens_flare_dispersal", 0.3)
            lens_flare_node.quality = 'HIGH'
            comp_links.new(mix_flare_mask.outputs['Image'], lens_flare_node.inputs['Image'])

            # 5. 叠加光晕到原图（使用Mix节点，可动态更新强度）
            flare_intensity = config.get("lens_flare_intensity", 0.3)
            mix_flare_final = comp_nodes.new('CompositorNodeMixRGB')
            mix_flare_final.location = (x_offset + 800, y_offset - 200)
            mix_flare_final.label = "叠加镜头光晕"
            mix_flare_final.blend_type = 'ADD'
            mix_flare_final.inputs['Fac'].default_value = flare_intensity
            comp_links.new(current_output, mix_flare_final.inputs[1])
            comp_links.new(lens_flare_node.outputs['Image'], mix_flare_final.inputs[2])

            # 保存Mix节点引用，用于每帧更新强度
            self.lens_flare_mix_node = mix_flare_final

            current_output = mix_flare_final.outputs['Image']
            x_offset += 1000
            print(f"✅ 镜头光晕: 阈值={flare_threshold}, 强度={flare_intensity}, 鬼影数={lens_flare_node.iterations}")

            # 连接可视化：镜头光晕
            if "lens_flare" in visualization_outputs:
                comp_links.new(current_output, visualization_outputs["lens_flare"].inputs[0])
        else:
            # 镜头光晕关闭时，也要连接可视化输出
            if "lens_flare" in visualization_outputs:
                comp_links.new(current_output, visualization_outputs["lens_flare"].inputs[0])
            self.lens_flare_mix_node = None

        # ========== 镜头畸变（Lens Distortion）==========
        if config.get("enable_lens_distortion", False):
            k1 = config.get("lens_distortion_k1", 0.0)
            k2 = config.get("lens_distortion_k2", 0.0)

            lens_dist = comp_nodes.new('CompositorNodeLensdist')
            lens_dist.location = (x_offset, y_offset)
            lens_dist.label = "镜头畸变"
            lens_dist.inputs['Distort'].default_value = k1  # 径向畸变
            lens_dist.inputs['Dispersion'].default_value = 0.0  # 不使用色散（单独处理）
            lens_dist.use_fit = True

            comp_links.new(current_output, lens_dist.inputs['Image'])
            current_output = lens_dist.outputs['Image']
            x_offset += 300
            print(f"✅ 镜头畸变: K1={k1}, K2={k2} (桶形/枕形畸变)")

            self.lens_distortion_main_node = lens_dist
        else:
            self.lens_distortion_main_node = None

        # ========== 光学色散（Chromatic Aberration）==========
        if config.get("enable_chromatic_aberration", False):
            dispersion = config.get("chromatic_aberration_dispersion", 0.01)

            # Lens Distortion 节点用于模拟色散
            lens_distortion = comp_nodes.new('CompositorNodeLensdist')
            lens_distortion.location = (x_offset, y_offset)
            lens_distortion.label = "光学色散"
            lens_distortion.inputs['Dispersion'].default_value = dispersion  # 色散强度

            # Blender 4.5兼容性：Distort输入可能不存在或名称改变
            try:
                if 'Distort' in lens_distortion.inputs:
                    lens_distortion.inputs['Distort'].default_value = 0.0  # 不需要畸变
            except (KeyError, AttributeError):
                # Blender 4.5中可能没有这个输入，跳过
                pass

            lens_distortion.use_fit = True  # 自动适配画面

            comp_links.new(current_output, lens_distortion.inputs['Image'])
            current_output = lens_distortion.outputs['Image']
            x_offset += 300
            print(f"✅ 光学色散: 强度={dispersion} (红蓝溢色效果)")

            # 连接可视化：光学色散
            if "chromatic" in visualization_outputs:
                comp_links.new(current_output, visualization_outputs["chromatic"].inputs[0])

            # 保存节点引用，用于每帧更新色散强度
            self.lens_distortion_node = lens_distortion
        else:
            # 色散关闭时，也要连接可视化输出（显示未经色散处理的图）
            if "chromatic" in visualization_outputs:
                comp_links.new(current_output, visualization_outputs["chromatic"].inputs[0])
            self.lens_distortion_node = None

        # ========== 传感器噪声（物理准确模型）- 将在NumPy后处理中应用 ==========
        # 散粒噪声 (Shot Noise) + 读出噪声 (Read Noise)
        # 注意：噪声将在渲染后通过 NumPy 后处理添加，而非在 Compositor 节点中
        # 这样可以实现依赖于像素亮度的泊松分布散粒噪声

        # 保存噪声配置供后续使用
        self.sensor_noise_enabled = config.get("sensor_noise_enabled", False)
        self.shot_noise_scale = config.get("shot_noise_scale", 0.01)  # 散粒噪声强度（标准差 = sqrt(signal) * scale）
        self.read_noise_std = config.get("read_noise_std", 0.005)    # 读出噪声标准差（固定值）
        self.hot_pixels = config.get("sensor_hot_pixels", False)
        self.hot_pixels_amount = config.get("sensor_hot_pixels_amount", 0.001)

        if self.sensor_noise_enabled:
            print(f"✅ 传感器噪声（物理模型）: "
                  f"散粒噪声={self.shot_noise_scale}, "
                  f"读出噪声σ={self.read_noise_std}"
                  f"{', 热像素=' + str(self.hot_pixels_amount*100) + '%' if self.hot_pixels else ''}")
            print(f"   📌 噪声模型: 散粒噪声(泊松分布) + 读出噪声(高斯分布)")
            print(f"   📌 将在渲染后通过NumPy后处理应用")
        else:
            print("⚠️ 传感器噪声: 已禁用")

        # ========== 最终输出节点：Composite (带光效的训练图) ==========
        # 在最终输出前保存噪声前的版本（用于可视化）
        before_noise_output = current_output

        # 连接可视化：噪声前
        if "before_noise" in visualization_outputs:
            comp_links.new(before_noise_output, visualization_outputs["before_noise"].inputs[0])

        # 连接可视化：最终结果（在 composite 之前）
        if "final" in visualization_outputs:
            comp_links.new(current_output, visualization_outputs["final"].inputs[0])

        composite = comp_nodes.new('CompositorNodeComposite')
        composite.location = (x_offset, y_offset + 100)
        composite.label = "最终输出 (带光效+噪点)"

        # 连接到最终输出
        comp_links.new(current_output, composite.inputs['Image'])

        # 从配置参数设置分辨率与质量
        self.scene.render.resolution_x = config["resolution_x"]
        self.scene.render.resolution_y = config["resolution_y"]
        self.scene.render.resolution_percentage = 100
        self.scene.cycles.samples = config["samples"]
        print(f"✅ 分辨率: {self.scene.render.resolution_x}x{self.scene.render.resolution_y}, 采样: {self.scene.cycles.samples}")

        # 坐标系转化（必须在load_stk_data之前定义，因为地球反射光计算需要用到）
        self.scale_factor = 0.001  # 将STK的公里单位转换为Blender的米单位
        self.axis_conversion = Matrix.Rotation(radians(90), 4, 'X')

        # 加载轨道与姿态
        self.load_stk_data()

        # === 光照强度模式配置 ===
        self.light_energy_random = config.get("light_energy_random", False)
        # 始终初始化 min/max 属性，避免访问不存在的属性
        self.light_energy_min = config["ENERA"]
        self.light_energy_max = config["ENERB"]

        if self.light_energy_random:
            # 随机模式：每帧随机生成
            self.light_energy = None  # 每帧动态生成
            print(f"✅ 光照强度: 随机模式 ({self.light_energy_min:.1f}-{self.light_energy_max:.1f})")
        elif config["LIGHT_ENERGY"] is not None:
            # 固定模式：使用指定值
            self.light_energy = config["LIGHT_ENERGY"]
            print(f"✅ 光照强度: {self.light_energy:.1f} (固定值)")
        else:
            # 遗留兼容：单次随机（整个序列固定）
            self.light_energy = random.uniform(config["ENERA"], config["ENERB"])
            print(f"✅ 光照强度: {self.light_energy:.1f} (序列固定随机)")

        # FOV
        self.camera_fov = config["FOV"]
        self.camera.data.angle = radians(config["FOV"])

        # === 相机镜头参数 ===
        self.camera.data.lens = config.get("camera_focal_length", 50)  # 焦距（mm）
        self.camera.data.sensor_width = config.get("camera_sensor_width", 36.0)  # 传感器宽度（mm）
        sensor_fit = config.get("camera_sensor_fit", "AUTO")
        if sensor_fit == "HORIZONTAL":
            self.camera.data.sensor_fit = 'HORIZONTAL'
        elif sensor_fit == "VERTICAL":
            self.camera.data.sensor_fit = 'VERTICAL'
        else:
            self.camera.data.sensor_fit = 'AUTO'
        print(f"✅ 相机镜头: 焦距={self.camera.data.lens}mm, 传感器={self.camera.data.sensor_width}mm, 适配={sensor_fit}")

        # === 景深设置 ===
        if config.get("enable_dof", False):
            self.camera.data.dof.use_dof = True
            self.camera.data.dof.aperture_fstop = config.get("camera_fstop", 2.8)
            self.camera.data.dof.aperture_blades = config.get("camera_aperture_blades", 6)

            # 对焦设置
            if config.get("camera_autofocus", True):
                # 自动对焦到跟踪目标（sat_center）
                focus_target = bpy.data.objects.get("sat_center")
                if focus_target:
                    self.camera.data.dof.focus_object = focus_target
                    print(f"✅ 景深已启用: F/{self.camera.data.dof.aperture_fstop}, 自动对焦到卫星中心")
                else:
                    # 如果没有跟踪目标，使用手动对焦距离
                    self.camera.data.dof.focus_distance = config.get("camera_focus_distance", 10.0)
                    print(f"✅ 景深已启用: F/{self.camera.data.dof.aperture_fstop}, 对焦距离={self.camera.data.dof.focus_distance}m")
            else:
                # 手动对焦距离
                self.camera.data.dof.focus_distance = config.get("camera_focus_distance", 10.0)
                print(f"✅ 景深已启用: F/{self.camera.data.dof.aperture_fstop}, 对焦距离={self.camera.data.dof.focus_distance}m")
        else:
            self.camera.data.dof.use_dof = False
            print("⚠️ 景深已禁用")

        # 创建标注对象
        self.objects = self.create_objects()


    # =============================================================
    # 读取 STK 位置数据
    # =============================================================
    def read_stk_position(self, csv_path):
        """读取STK位置数据（使用统一验证）"""
        df = self._load_and_validate_csv(csv_path, "位置数据")
        df.columns = [c.split()[0] for c in df.columns]
        df['Time'] = pd.to_datetime(df['Time'], format='mixed', dayfirst=False, errors='coerce')
        print(f"✅ 位置数据加载成功: {len(df)} 行")
        return df[['Time', 'x', 'y', 'z', 'vx', 'vy', 'vz']]

    def read_stk_euler(self, csv_path):
        """读取STK欧拉角（使用统一验证）"""
        df = self._load_and_validate_csv(csv_path, "姿态数据")
        df.columns = [c.split()[0] for c in df.columns]
        df['Time'] = pd.to_datetime(df['Time'], format='mixed', dayfirst=False, errors='coerce')
        print(f"✅ 姿态数据加载成功: {len(df)} 行")
        return df[['Time', 'A', 'B', 'C']]

    # =============================================================
    # 合并 位置 + 姿态
    # =============================================================
    def merge_pos_att(self, pos_df, att_df):
        pos_df = pos_df.sort_values("Time")
        att_df = att_df.sort_values("Time")

        merged = pd.merge_asof(
            pos_df, att_df, on="Time",
            direction="nearest",
            tolerance=pd.Timedelta("1s")
        )

        merged = merged.dropna().reset_index(drop=True)
        print("位置帧数:", len(pos_df), "姿态帧数:", len(att_df), "合并后帧数:", len(merged))
        return merged

    # =============================================================
    # 总数据加载函数
    # =============================================================
    def load_stk_data(self):
        """
        加载轨道数据
        根据配置中的 'data_source' 选择数据源：
        - 'STK': 使用STK CSV文件（默认）
        - 'SPEEDPLUS': 使用SPEED+ CSV文件（固定姿态）
        """
        data_source = self.config.get('data_source', 'STK')

        if data_source == 'SPEEDPLUS':
            print("\n" + "="*60)
            print("📸 使用SPEED+ CSV数据源（固定姿态渲染）")
            print("="*60)
            self.data_source = 'SPEEDPLUS'
            self.load_speedplus_data()
        else:
            print("\n" + "="*60)
            print("🛰️ 使用STK CSV数据源（轨道仿真）")
            print("="*60)
            self.data_source = 'STK'
            obs_pos_path = STK_PATHS["OBS_POS"]
            obs_att_path = STK_PATHS["OBS_ATT"]
            tgt_pos_path = STK_PATHS["TGT_POS"]
            tgt_att_path = STK_PATHS["TGT_ATT"]

            obs_pos = self.read_stk_position(obs_pos_path)
            tgt_pos = self.read_stk_position(tgt_pos_path)

            obs_att = self.read_stk_euler(obs_att_path)
            tgt_att = self.read_stk_euler(tgt_att_path)

            self.obs_data = self.merge_pos_att(obs_pos, obs_att)
            self.tgt_data = self.merge_pos_att(tgt_pos, tgt_att)

            print(f"MSX数据帧数: {len(self.obs_data)}")
            print(f"CloudSat数据帧数: {len(self.tgt_data)}")

            # ====== 创建地球反射光（Earth Bounce Light）======
            # 在读取轨道数据后设置，因为自动模式需要使用轨道数据
            self.earth_light = None
            if config.get("enable_earth_light", True):
                self._setup_earth_light()
            else:
                # 如果禁用，删除已存在的地球反射光
                existing_earth_light = bpy.data.objects.get("EarthLight")
                if existing_earth_light:
                    bpy.data.objects.remove(existing_earth_light, do_unlink=True)
                print("❌ 地球反射光已禁用")

    # =============================================================
    # SPEED+ CSV 数据加载（固定姿态）
    # =============================================================
    def read_speedplus_csv(self, csv_path):
        """
        读取SPEED+ CSV文件中的姿态数据

        支持两种格式：
        1. 简化格式（12列）：filename, x1, y1, x2, y2, qw, qx, qy, qz, x, y, z
        2. 完整格式（34列）：filename, [22个关键点坐标], qx, qy, qz, qw, x, y, z, [额外数据]

        返回: DataFrame，包含 ['frame_id', 'qx', 'qy', 'qz', 'qw', 'x', 'y', 'z']
        """
        pose_data = []

        with open(csv_path, 'r') as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                if len(row) < 12:
                    print(f"⚠️ 第 {i+1} 行数据不完整（列数: {len(row)}），跳过")
                    continue

                try:
                    # 判断格式
                    if len(row) >= 30:
                        # 完整格式（34列）
                        # 四元数（第24-27列，索引23-26）：qx, qy, qz, qw
                        qx = float(row[23])
                        qy = float(row[24])
                        qz = float(row[25])
                        qw = float(row[26])
                        # 位置（第28-30列，索引27-29）
                        x = float(row[27])
                        y = float(row[28])
                        z = float(row[29])
                    else:
                        # 简化格式（12列）
                        # 四元数（第6-9列，索引5-8）：qw, qx, qy, qz
                        qw = float(row[5])
                        qx = float(row[6])
                        qy = float(row[7])
                        qz = float(row[8])
                        # 位置（第10-12列，索引9-11）
                        x = float(row[9])
                        y = float(row[10])
                        z = float(row[11])

                    pose_data.append({
                        'frame_id': i,
                        'qx': qx,
                        'qy': qy,
                        'qz': qz,
                        'qw': qw,
                        'x': x,
                        'y': y,
                        'z': z
                    })
                except (ValueError, IndexError) as e:
                    print(f"⚠️ 第 {i+1} 行数据解析失败: {e}，跳过")
                    continue

        df = pd.DataFrame(pose_data)
        print(f"✅ SPEED+ CSV加载成功: {len(df)} 条姿态数据")
        return df

    def load_speedplus_data(self):
        """
        加载SPEED+ CSV数据（只有一个目标，不需要obs/tgt分离）

        SPEED+模式特点：
        - 目标卫星：使用CSV中的姿态数据（会旋转和移动）
        - 相机：固定在配置的位置（不移动），始终看向卫星中心
        """
        csv_path = SPEEDPLUS_CSV_PATH

        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"❌ SPEED+ CSV文件不存在: {csv_path}")

        # 读取SPEED+ CSV
        self.tgt_data = self.read_speedplus_csv(csv_path)

        # 创建相机固定位置的数据
        # 从配置读取相机位置，默认在原点前方10米
        camera_fixed_pos = self.config.get("speedplus_camera_position", [0, -10, 0])

        # 为每一帧创建固定的相机位置数据
        camera_data = []
        for i in range(len(self.tgt_data)):
            camera_data.append({
                'frame_id': i,
                'x': camera_fixed_pos[0],
                'y': camera_fixed_pos[1],
                'z': camera_fixed_pos[2],
                # 相机姿态不重要（因为有Track To约束），但需要提供占位数据
                'qx': 0.0, 'qy': 0.0, 'qz': 0.0, 'qw': 1.0
            })

        self.obs_data = pd.DataFrame(camera_data)

        print(f"📸 SPEED+ 姿态数据帧数: {len(self.tgt_data)}")
        print(f"📷 相机固定位置: ({camera_fixed_pos[0]:.2f}, {camera_fixed_pos[1]:.2f}, {camera_fixed_pos[2]:.2f})")

        # 设置地球反射光
        self.earth_light = None
        if config.get("enable_earth_light", True):
            self._setup_earth_light()
        else:
            existing_earth_light = bpy.data.objects.get("EarthLight")
            if existing_earth_light:
                bpy.data.objects.remove(existing_earth_light, do_unlink=True)
            print("❌ 地球反射光已禁用")

    # =============================================================
    # STK 转 Blender 坐标 + 姿态
    # =============================================================
    def convert_stk_to_blender(self, row):
        pos = Vector((row['x'], row['y'], row['z'])) * self.scale_factor
        pos = self.axis_conversion @ pos

        yaw = radians(row['A'])
        pitch = radians(row['B'])
        roll = radians(row['C'])

        rot = Euler((roll, pitch, yaw), 'XYZ')
        return pos, rot

    # =============================================================
    # SPEED+ 转 Blender 坐标 + 姿态（四元数）
    # =============================================================
    def convert_speedplus_to_blender(self, row):
        """
        将SPEED+ CSV中的四元数姿态转换为Blender坐标系

        参数:
            row: DataFrame行，包含 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'

        返回:
            pos: Vector - 位置
            rot: Quaternion - 旋转

        注意：SPEED+数据不使用STK的scale_factor（0.001），
              而是使用专用的speedplus_scale_factor（默认1.0）
        """
        # 位置转换 - 使用SPEED+专用的缩放因子
        speedplus_scale = self.config.get('speedplus_scale_factor', 1.0)
        pos = Vector((row['x'], row['y'], row['z'])) * speedplus_scale

        # 坐标系转换（可配置是否启用）
        if self.config.get('speedplus_use_axis_conversion', True):
            pos = self.axis_conversion @ pos

        # 四元数转换
        # Blender四元数顺序: (w, x, y, z)
        quat = Quaternion((row['qw'], row['qx'], row['qy'], row['qz']))

        # 应用坐标系转换到旋转（如果启用）
        if self.config.get('speedplus_use_axis_conversion', True):
            rot_matrix = quat.to_matrix().to_4x4()
            rot_matrix = self.axis_conversion @ rot_matrix @ self.axis_conversion.inverted()
            rot = rot_matrix.to_quaternion()
        else:
            rot = quat

        return pos, rot

    # =============================================================
    # 对象列表构建
    # =============================================================
    def create_objects(self):
        """
        根据 obj_class_mapping 创建对象字典
        返回: {对象名: (Blender对象, 类别ID)}
        """
        print(f"\n🔍 调试 create_objects():")
        print(f"   self.obj_class_mapping = {self.obj_class_mapping}")
        print(f"   类型: {type(self.obj_class_mapping)}")
        print(f"   大小: {len(self.obj_class_mapping)}")

        obj_dict = {}
        for obj_name, class_id in self.obj_class_mapping.items():
            print(f"   检查对象: {obj_name} (类别{class_id})")
            if obj_name in bpy.data.objects:
                obj_dict[obj_name] = (bpy.data.objects[obj_name], class_id)
                print(f"   ✅ YOLO对象: {obj_name} -> 类别ID {class_id}")
            else:
                print(f"   ⚠️ 对象未找到: {obj_name}")

        print(f"   最终 obj_dict 大小: {len(obj_dict)}")

        if not obj_dict:
            print(f"❌ 严重警告: 没有找到任何匹配的对象！")
            print(f"   场景中的MESH对象: {[obj.name for obj in bpy.data.objects if obj.type == 'MESH']}")
            print(f"   配置中的对象: {list(self.obj_class_mapping.keys())}")

        return obj_dict

    # =============================================================
    # 创建地球反射光
    # =============================================================
    def _setup_earth_light(self):
        """
        创建模拟地球反射的环境光（World Environment Light）
        使用 Light Path 节点让背景对相机保持纯黑，但物体仍接收环境光照明

        特点：
        - 使用 World 环境光实现全局照明
        - 柔和的蓝白色光线（模拟地球大气反射）
        - 背景对相机保持纯黑，避免影响渲染结果
        - 物体仍然接收环境光照明
        """
        # 确保 World 存在
        if self.scene.world is None:
            self.scene.world = bpy.data.worlds.new("World")
        self.scene.world.use_nodes = True

        world_tree = self.scene.world.node_tree
        world_tree.nodes.clear()

        # 获取地球反照光参数
        auto_mode = self.config.get("earth_light_auto", False)

        if auto_mode:
            # 自动模式：根据轨道高度计算
            earth_params = self._calculate_earth_light_params()
            earth_strength = earth_params["energy"] * 0.01  # 转换为环境光强度
            print(f"🌍 地球反射光（自动模式-环境光）:")
            print(f"   平均轨道高度: {earth_params['orbit_altitude_km']:.1f} km")
            print(f"   计算的环境光强度: {earth_strength:.3f}")
        else:
            # 手动模式
            earth_strength = self.config.get("earth_light_energy", 50) * 0.01
            print(f"🌍 地球反射光（手动模式-环境光）")
            print(f"   环境光强度: {earth_strength:.3f}")

        # 设置环境光颜色（蓝白色，模拟地球大气反射）
        earth_color = self.config.get("earth_light_color", [0.7, 0.85, 1.0])

        # 创建节点
        light_path = world_tree.nodes.new('ShaderNodeLightPath')
        bg_black = world_tree.nodes.new('ShaderNodeBackground')
        bg_earth = world_tree.nodes.new('ShaderNodeBackground')
        mix_shader = world_tree.nodes.new('ShaderNodeMixShader')
        output_node = world_tree.nodes.new('ShaderNodeOutputWorld')

        # 设置纯黑背景
        bg_black.inputs['Color'].default_value = (0.0, 0.0, 0.0, 1.0)
        bg_black.inputs['Strength'].default_value = 0.0

        # 设置地球反照光
        bg_earth.inputs['Color'].default_value = (earth_color[0], earth_color[1], earth_color[2], 1.0)
        bg_earth.inputs['Strength'].default_value = earth_strength

        # 连接节点：使用Light Path的Is Camera Ray来判断
        # 如果是相机射线，显示黑色背景；否则使用地球反照光
        world_tree.links.new(light_path.outputs['Is Camera Ray'], mix_shader.inputs['Fac'])
        world_tree.links.new(bg_earth.outputs['Background'], mix_shader.inputs[1])  # 非相机射线用这个
        world_tree.links.new(bg_black.outputs['Background'], mix_shader.inputs[2])  # 相机射线用这个
        world_tree.links.new(mix_shader.outputs['Shader'], output_node.inputs['Surface'])

        print(f"   ☀️ 最终参数: 环境光强度={earth_strength:.3f}, "
              f"颜色=RGB({earth_color[0]:.2f}, {earth_color[1]:.2f}, {earth_color[2]:.2f})")
        print(f"   ✅ 背景对相机保持纯黑，物体接收环境光照明")

        # 清理可能存在的旧区域光对象
        old_earth_light = bpy.data.objects.get("EarthLight")
        if old_earth_light:
            bpy.data.objects.remove(old_earth_light, do_unlink=True)
            print("   🗑️ 已清理旧的区域光对象")

        self.earth_light = None  # 环境光不需要单独的对象

    def _calculate_earth_light_params(self):
        """
        根据卫星轨道文件第一帧数据计算地球反射光参数

        返回: dict {
            "distance": 光源到卫星的距离（Blender单位，米）,
            "size": 光源尺寸（米）,
            "energy": 光源强度,
            "orbit_radius_km": 轨道半径（公里）,
            "orbit_altitude_km": 轨道高度（公里，相对于地球表面）
        }
        """
        # 地球半径（公里）
        EARTH_RADIUS_KM = 6371.0

        # 使用第一帧数据计算轨道参数
        row = self.tgt_data.iloc[0]
        x, y, z = row['x'], row['y'], row['z']  # STK数据，单位：公里
        radius_km = np.sqrt(x**2 + y**2 + z**2)  # 到地球中心的距离（公里）
        orbit_altitude_km = radius_km - EARTH_RADIUS_KM  # 轨道高度（公里，相对于地球表面）

        # === 计算光源距离（Blender单位：米）===
        # 光源应该放在地球中心位置（原点），相对于卫星的距离就是轨道半径
        # 由于光源是卫星的子对象，需要设置为负的轨道半径（向下指向地球中心）
        distance_blender = radius_km * self.scale_factor  # 公里 → Blender单位（完整轨道半径）

        # === 计算光源尺寸（基于地球视角大小）===
        # 从卫星看地球的角直径 ≈ 2 * arctan(R_earth / orbit_radius)
        # 光源尺寸应该大致与地球在该距离的视角成比例
        earth_angular_size = 2 * np.arctan(EARTH_RADIUS_KM / radius_km)  # 弧度
        # 将角度转换为光源尺寸（经验公式）
        size_blender = earth_angular_size * distance_blender * 0.5  # 经验系数0.5
        # 限制尺寸范围（避免过小或过大）
        size_blender = np.clip(size_blender, 10.0, 500.0)

        # === 计算光源强度（基于距离衰减）===
        # 光强应该随着轨道高度增加而减弱（距离平方反比律的近似）
        base_energy = self.config.get("earth_light_energy_base", 100.0)  # 基准强度（在400km高度）
        reference_altitude = 400.0  # 参考高度（公里）
        # 能量随高度增加而减弱
        energy = base_energy * (reference_altitude / orbit_altitude_km) ** 0.5  # 平方根衰减（柔和一些）
        # 限制强度范围
        energy = np.clip(energy, 10.0, 500.0)

        return {
            "distance": distance_blender,
            "size": size_blender,
            "energy": energy,
            "orbit_radius_km": radius_km,
            "orbit_altitude_km": orbit_altitude_km
        }

    # =============================================================
    # 计算 main_axis 所有子对象的几何中心
    # =============================================================
    def compute_axis_children_bbox_center(self):
        """
        计算 main_axis 所有 MESH 子对象的包围盒几何中心（世界坐标）
        使用缓存的网格子对象列表

        返回:
            Vector: 几何中心的世界坐标
        """
        mesh_children = self._get_mesh_children()

        if not mesh_children:
            return self.axis.matrix_world.translation

        # 收集所有子对象的包围盒顶点（世界坐标）
        all_vertices = []
        for child in mesh_children:
            for corner in child.bound_box:
                world_pos = child.matrix_world @ Vector(corner)
                all_vertices.append(world_pos)

        # 计算总包围盒的几何中心
        if all_vertices:
            center = sum(all_vertices, Vector()) / len(all_vertices)
            print(f"✅ 计算得到 main_axis 子对象几何中心: ({center.x:.3f}, {center.y:.3f}, {center.z:.3f})")
            return center
        else:
            print("⚠️ 无法计算几何中心，返回 main_axis 位置")
            return self.axis.matrix_world.translation

    # =============================================================
    # 每帧生成随机参数（数据增强）- 使用统一框架
    # =============================================================
    def _generate_random_params_for_frame(self):
        """
        为当前帧生成随机参数（如果启用了随机模式）
        使用统一的参数配置框架，减少重复代码

        这个方法在每帧渲染开始时调用，生成：
        - 光照强度
        - 地球反射光强度
        - 镜头光晕强度
        - 传感器噪声参数
        - 光学色散强度
        - 运动模糊快门时间
        """
        random_params = []

        # 定义所有随机参数的配置
        param_configs = [
            # 光照强度（太阳光）
            {
                'enabled': self.light_energy_random,
                'attr': 'light_energy',
                'min': self.light_energy_min,
                'max': self.light_energy_max,
                'label': '光照强度',
                'format': '.1f'
            },
            # 地球反射光强度（仅手动模式）
            {
                'enabled': self.config.get("earth_light_energy_random", False) and not self.config.get("earth_light_auto", False),
                'attr': 'current_earth_light_energy',
                'min': self.config.get("earth_light_energy_min", 20),
                'max': self.config.get("earth_light_energy_max", 200),
                'label': '地球反射光',
                'format': '.1f',
                'callback': lambda value: setattr(self.earth_light.data, 'energy', value) if self.earth_light else None
            },
            # 镜头光晕强度
            {
                'enabled': self.config.get("lens_flare_intensity_random", False),
                'attr': 'current_lens_flare_intensity',
                'min': self.config.get("lens_flare_intensity_min", 0.1),
                'max': self.config.get("lens_flare_intensity_max", 0.5),
                'label': '镜头光晕',
                'format': '.3f',
                'callback': lambda value: setattr(self.lens_flare_mix_node.inputs['Fac'], 'default_value', value) if self.lens_flare_mix_node else None
            },
            # 散粒噪声
            {
                'enabled': self.config.get("shot_noise_scale_random", False),
                'attr': 'shot_noise_scale',
                'min': self.config.get("shot_noise_scale_min", 0.005),
                'max': self.config.get("shot_noise_scale_max", 0.05),
                'label': '散粒噪声',
                'format': '.4f'
            },
            # 读出噪声
            {
                'enabled': self.config.get("read_noise_std_random", False),
                'attr': 'read_noise_std',
                'min': self.config.get("read_noise_std_min", 0.002),
                'max': self.config.get("read_noise_std_max", 0.02),
                'label': '读出噪声',
                'format': '.4f'
            },
            # 光学色散
            {
                'enabled': self.config.get("chromatic_aberration_random", False),
                'attr': 'current_chromatic_aberration',
                'min': self.config.get("chromatic_aberration_min", 0.005),
                'max': self.config.get("chromatic_aberration_max", 0.03),
                'label': '光学色散',
                'format': '.4f',
                'callback': lambda value: setattr(self.lens_distortion_node.inputs['Dispersion'], 'default_value', value) if self.lens_distortion_node else None
            },
            # 运动模糊快门时间
            {
                'enabled': self.config.get("motion_blur_shutter_random", False),
                'attr': 'current_motion_blur_shutter',
                'min': self.config.get("motion_blur_shutter_min", 0.3),
                'max': self.config.get("motion_blur_shutter_max", 0.8),
                'label': '快门时间',
                'format': '.3f',
                'callback': lambda value: setattr(self.scene.render, 'motion_blur_shutter', value) if self.config.get("enable_motion_blur", False) else None
            },
        ]

        # 统一处理所有随机参数
        for cfg in param_configs:
            if cfg['enabled']:
                value = random.uniform(cfg['min'], cfg['max'])
                setattr(self, cfg['attr'], value)
                random_params.append(f"{cfg['label']}={value:{cfg['format']}}")

                # 执行回调（如果有）
                if 'callback' in cfg and cfg['callback']:
                    cfg['callback'](value)

        # 设置默认值（对于未启用随机的参数）
        if not self.config.get("earth_light_energy_random", False):
            self.current_earth_light_energy = None

        if not self.config.get("lens_flare_intensity_random", False):
            self.current_lens_flare_intensity = self.config.get("lens_flare_intensity", 0.3)

        if not self.config.get("chromatic_aberration_random", False):
            self.current_chromatic_aberration = self.config.get("chromatic_aberration_dispersion", 0.01)

        if not self.config.get("motion_blur_shutter_random", False):
            self.current_motion_blur_shutter = self.config.get("motion_blur_shutter", 0.5)

        # 打印随机参数摘要
        if random_params:
            print(f"🎲 随机参数: {', '.join(random_params)}")

    # =============================================================
    # 每帧更新 main_axis / 相机
    # =============================================================
    def update_target(self, tgt_row):
        # 根据数据源选择转换方法
        if self.data_source == 'SPEEDPLUS':
            pos, rot = self.convert_speedplus_to_blender(tgt_row)
            # SPEED+使用四元数
            self.axis.rotation_mode = 'QUATERNION'

            # 应用旋转偏移（如果配置了）
            if 'speedplus_rotation_offset' in self.config:
                offset = self.config['speedplus_rotation_offset']
                # 将欧拉角偏移（度）转换为四元数
                offset_euler = Euler((radians(offset[0]), radians(offset[1]), radians(offset[2])), 'XYZ')
                offset_quat = offset_euler.to_quaternion()
                # 叠加旋转：先应用数据旋转，再应用偏移
                rot = rot @ offset_quat

            self.axis.rotation_quaternion = rot
        else:
            pos, rot = self.convert_stk_to_blender(tgt_row)
            # STK使用欧拉角
            self.axis.rotation_mode = 'XYZ'
            self.axis.rotation_euler = rot

        self.axis.location = pos

        # 更新视图层，让父子关系生效（Blender 自动传播变换到子对象）
        bpy.context.view_layer.update()

    # 相机==========================================================
    def update_camera(self, obs_row, tgt_row):
        # 根据数据源选择转换方法
        if self.data_source == 'SPEEDPLUS':
            # SPEED+模式下，相机位置从配置或固定位置
            # 可以使用tgt位置计算相对位置，或使用固定的观测位置
            cam_pos, _ = self.convert_speedplus_to_blender(obs_row)
        else:
            cam_pos, _ = self.convert_stk_to_blender(obs_row)

        self.camera.location = cam_pos

        bpy.context.view_layer.update()

        target_world = self.track_target.matrix_world.translation
        ndc = world_to_camera_view(self.scene, self.camera, target_world)
        print(f"NDC center: x={ndc.x:.3f}, y={ndc.y:.3f}, z={ndc.z:.3f}")

        # === 真实太空平行光：强制使用 SUN 光源（模拟太阳） ===
        lighting_mode = self.config.get("lighting_mode", "space")  # "space" 或 "studio"

        if lighting_mode == "studio":
            # === 工作室模式：背景 + 主光源 + 补光 ===
            # 1. 设置背景（考虑地球反照光）
            if self.scene.world is None:
                self.scene.world = bpy.data.worlds.new("World")
            self.scene.world.use_nodes = True
            world_tree = self.scene.world.node_tree
            world_tree.nodes.clear()

            # 检查是否启用地球反照光
            if self.config.get("enable_earth_light", False):
                # 使用 Light Path 节点实现：背景纯黑，物体接收环境光
                earth_color = self.config.get("earth_light_color", [0.7, 0.85, 1.0])
                auto_mode = self.config.get("earth_light_auto", False)
                if auto_mode:
                    earth_params = self._calculate_earth_light_params()
                    earth_strength = earth_params["energy"] * 0.01
                else:
                    earth_strength = self.config.get("earth_light_energy", 50) * 0.01

                # 创建节点
                light_path = world_tree.nodes.new('ShaderNodeLightPath')
                bg_black = world_tree.nodes.new('ShaderNodeBackground')
                bg_earth = world_tree.nodes.new('ShaderNodeBackground')
                mix_shader = world_tree.nodes.new('ShaderNodeMixShader')
                output_node = world_tree.nodes.new('ShaderNodeOutputWorld')

                # 设置纯黑背景
                bg_black.inputs['Color'].default_value = (0.0, 0.0, 0.0, 1.0)
                bg_black.inputs['Strength'].default_value = 0.0

                # 设置地球反照光
                bg_earth.inputs['Color'].default_value = (earth_color[0], earth_color[1], earth_color[2], 1.0)
                bg_earth.inputs['Strength'].default_value = earth_strength

                # 连接节点：相机射线显示黑色，非相机射线使用地球反照光
                world_tree.links.new(light_path.outputs['Is Camera Ray'], mix_shader.inputs['Fac'])
                world_tree.links.new(bg_earth.outputs['Background'], mix_shader.inputs[1])
                world_tree.links.new(bg_black.outputs['Background'], mix_shader.inputs[2])
                world_tree.links.new(mix_shader.outputs['Shader'], output_node.inputs['Surface'])
            else:
                # 纯黑背景
                bg_node = world_tree.nodes.new('ShaderNodeBackground')
                bg_node.inputs['Color'].default_value = (0.0, 0.0, 0.0, 1.0)
                bg_node.inputs['Strength'].default_value = 0.0
                output_node = world_tree.nodes.new('ShaderNodeOutputWorld')
                world_tree.links.new(bg_node.outputs['Background'], output_node.inputs['Surface'])

            # 2. 主光源设置
            self.light.data.type = 'SUN'
            studio_energy = self.config.get("studio_light_energy", 8.0)
            self.light.data.energy = studio_energy
            self.light.data.angle = 0.5  # 柔和阴影
            # 使用配置的角度
            studio_fu = self.config.get("studio_light_fu", 45)
            studio_ce = self.config.get("studio_light_ce", 45)
            self.light.rotation_euler = Euler((radians(studio_fu), radians(studio_ce), 0), 'XYZ')

            # 3. 创建补光（Fill Light）- 照亮阴影区域
            fill_light_name = "StudioFillLight"
            if fill_light_name in bpy.data.objects:
                fill_light_obj = bpy.data.objects[fill_light_name]
            else:
                fill_light_data = bpy.data.lights.new(name=fill_light_name, type='SUN')
                fill_light_obj = bpy.data.objects.new(name=fill_light_name, object_data=fill_light_data)
                self.scene.collection.objects.link(fill_light_obj)
                print(f"✅ 创建工作室补光: {fill_light_name}")

            # 补光设置：较低能量，从相反方向照射
            fill_energy = self.config.get("studio_fill_energy", 3.0)
            fill_light_obj.data.type = 'SUN'
            fill_light_obj.data.energy = fill_energy
            fill_light_obj.data.angle = 1.0  # 非常柔和
            # 补光从相对的方向照射（主光对面）
            fill_light_obj.rotation_euler = Euler((radians(180 - studio_fu), radians(180 + studio_ce), 0), 'XYZ')

            print(f"💡 工作室光照: 主光={studio_energy}, 补光={fill_energy}, 角度=({studio_fu}°, {studio_ce}°)")
        else:
            # === 太空模式：背景 + 平行光 ===
            # 设置背景（考虑地球反照光）
            if self.scene.world is None:
                self.scene.world = bpy.data.worlds.new("World")
            self.scene.world.use_nodes = True
            world_tree = self.scene.world.node_tree
            world_tree.nodes.clear()

            # 检查是否启用地球反照光
            if self.config.get("enable_earth_light", False):
                # 使用 Light Path 节点实现：背景纯黑，物体接收环境光
                earth_color = self.config.get("earth_light_color", [0.7, 0.85, 1.0])
                auto_mode = self.config.get("earth_light_auto", False)
                if auto_mode:
                    earth_params = self._calculate_earth_light_params()
                    earth_strength = earth_params["energy"] * 0.01
                else:
                    earth_strength = self.config.get("earth_light_energy", 50) * 0.01

                # 创建节点
                light_path = world_tree.nodes.new('ShaderNodeLightPath')
                bg_black = world_tree.nodes.new('ShaderNodeBackground')
                bg_earth = world_tree.nodes.new('ShaderNodeBackground')
                mix_shader = world_tree.nodes.new('ShaderNodeMixShader')
                output_node = world_tree.nodes.new('ShaderNodeOutputWorld')

                # 设置纯黑背景
                bg_black.inputs['Color'].default_value = (0.0, 0.0, 0.0, 1.0)
                bg_black.inputs['Strength'].default_value = 0.0

                # 设置地球反照光
                bg_earth.inputs['Color'].default_value = (earth_color[0], earth_color[1], earth_color[2], 1.0)
                bg_earth.inputs['Strength'].default_value = earth_strength

                # 连接节点：相机射线显示黑色，非相机射线使用地球反照光
                world_tree.links.new(light_path.outputs['Is Camera Ray'], mix_shader.inputs['Fac'])
                world_tree.links.new(bg_earth.outputs['Background'], mix_shader.inputs[1])
                world_tree.links.new(bg_black.outputs['Background'], mix_shader.inputs[2])
                world_tree.links.new(mix_shader.outputs['Shader'], output_node.inputs['Surface'])
            else:
                # 纯黑背景
                bg_node = world_tree.nodes.new('ShaderNodeBackground')
                bg_node.inputs['Color'].default_value = (0.0, 0.0, 0.0, 1.0)
                bg_node.inputs['Strength'].default_value = 0.0
                output_node = world_tree.nodes.new('ShaderNodeOutputWorld')
                world_tree.links.new(bg_node.outputs['Background'], output_node.inputs['Surface'])

            # 太阳光设置
            self.light.data.type = 'SUN'
            self.light.data.energy = self.light_energy
            sun_angle = self.config.get("SUN_ANGLE", 0.0091)
            self.light.data.angle = sun_angle

            # 光源方向缓存优化
            current_light_angles = (self.config["RAD_FU"], self.config["RAD_CE"])
            if self._cached_light_rotation != current_light_angles:
                self.light.rotation_euler = Euler((radians(self.config["RAD_FU"]),
                                                   radians(self.config["RAD_CE"]), 0), 'XYZ')
                self._cached_light_rotation = current_light_angles
                print(f"☀️ 太阳光（SUN）: 方向=({self.config['RAD_FU']}°, {self.config['RAD_CE']}°), 能量={self.light_energy:.1f}, 角度={sun_angle:.5f}弧度 ({np.degrees(sun_angle):.3f}°)")

    # =============================================================
    # bbox（使用 NumPy 向量化优化）
    # =============================================================
    def find_bbox(self, obj_eval, cam_eval):
        """
        计算对象的2D边界框（使用NumPy向量化加速）

        性能优化：
        - 使用 foreach_get 批量读取顶点
        - 使用 NumPy 矩阵运算代替 Python 循环
        - 缓存相机投影矩阵
        """
        deps = bpy.context.evaluated_depsgraph_get()
        mesh = obj_eval.to_mesh(preserve_all_data_layers=True, depsgraph=deps)

        if mesh is None or len(mesh.vertices) == 0:
            return None

        # 使用 foreach_get 批量读取顶点坐标
        num_verts = len(mesh.vertices)
        verts = np.empty(num_verts * 3, dtype=np.float32)
        mesh.vertices.foreach_get('co', verts)
        verts = verts.reshape(-1, 3)

        # 转换到世界坐标（使用 NumPy 矩阵运算）
        obj_matrix = np.array(obj_eval.matrix_world, dtype=np.float32)
        # 齐次坐标：添加第4列（全1）
        verts_homo = np.hstack([verts, np.ones((num_verts, 1), dtype=np.float32)])
        # 批量变换：(4x4) @ (Nx4).T = (4xN) -> (Nx4).T
        world_verts = (obj_matrix @ verts_homo.T).T[:, :3]

        # 获取或计算相机投影矩阵（带缓存）
        frame_key = self.scene.frame_current
        if frame_key not in self._camera_projection_cache:
            # 计算相机的完整投影矩阵
            cam_matrix = np.array(cam_eval.matrix_world.inverted(), dtype=np.float32)

            # 获取相机内参
            render = self.scene.render
            aspect_ratio = render.resolution_x / render.resolution_y
            sensor_width = cam_eval.data.sensor_width
            focal_length = cam_eval.data.lens

            # 计算投影参数
            if cam_eval.data.sensor_fit == 'VERTICAL':
                sensor_height = sensor_width
                sensor_width = sensor_width * aspect_ratio
            else:
                sensor_height = sensor_width / aspect_ratio

            # 缓存投影信息
            self._camera_projection_cache[frame_key] = {
                'cam_matrix': cam_matrix,
                'sensor_width': sensor_width,
                'sensor_height': sensor_height,
                'focal_length': focal_length,
                'resolution_x': render.resolution_x,
                'resolution_y': render.resolution_y,
            }

        proj_info = self._camera_projection_cache[frame_key]

        # 转换到相机坐标系
        world_verts_homo = np.hstack([world_verts, np.ones((num_verts, 1), dtype=np.float32)])
        cam_verts = (proj_info['cam_matrix'] @ world_verts_homo.T).T[:, :3]

        # 过滤掉相机后面的顶点（z < 0）
        valid_mask = cam_verts[:, 2] < 0  # Blender 相机朝向 -Z
        if not valid_mask.any():
            obj_eval.to_mesh_clear()
            return None

        cam_verts_valid = cam_verts[valid_mask]

        # 投影到 NDC 空间
        # x_ndc = (x_cam / -z_cam) * (focal / sensor_width) * 0.5 + 0.5
        # y_ndc = (y_cam / -z_cam) * (focal / sensor_height) * 0.5 + 0.5
        z_cam = -cam_verts_valid[:, 2]  # 取反，因为相机朝向 -Z
        x_ndc = (cam_verts_valid[:, 0] / z_cam) * (proj_info['focal_length'] / proj_info['sensor_width']) * 0.5 + 0.5
        y_ndc = 1.0 - ((cam_verts_valid[:, 1] / z_cam) * (proj_info['focal_length'] / proj_info['sensor_height']) * 0.5 + 0.5)

        # 计算边界框
        x1 = float(np.clip(x_ndc.min(), 0.0, 1.0))
        x2 = float(np.clip(x_ndc.max(), 0.0, 1.0))
        y1 = float(np.clip(y_ndc.min(), 0.0, 1.0))
        y2 = float(np.clip(y_ndc.max(), 0.0, 1.0))

        obj_eval.to_mesh_clear()

        if x1 == x2 or y1 == y2:
            return None

        return (x1, y1), (x2, y2)

    # =============================================================
    # 渲染单个物体为透明背景 PNG，统计 alpha>0 的像素数
    # 使用 Workbench 引擎加速（极速预览引擎，毫秒级渲染）
    # =============================================================
    def render_object_mask_pixels(self, obj_name: str) -> int:
        """
        在当前相机姿态、当前帧下：
        只渲染 obj_name 这个物体到一个临时 PNG 文件，
        再读取该 PNG，统计 alpha>0 的像素数，作为该物体在图像中的投影面积（像素）。

        性能优化：使用 Workbench 引擎（极速预览），渲染纯色蒙版只需几毫秒

        ⚠️ 关键修复：禁用 Compositor，避免覆盖 File Output 节点的输出
        """
        scene = self.scene
        obj = bpy.data.objects.get(obj_name)
        if obj is None:
            print(f"⚠ render_object_mask_pixels: 找不到物体 {obj_name}")
            return 0

        width  = scene.render.resolution_x
        height = scene.render.resolution_y
        total_pixels = width * height

        # 备份状态
        orig_hide_render = {o.name: o.hide_render for o in scene.objects}
        orig_film_transparent = scene.render.film_transparent
        orig_filepath = scene.render.filepath
        orig_engine = scene.render.engine  # 备份渲染引擎
        orig_color_mode = scene.render.image_settings.color_mode
        orig_use_nodes = scene.use_nodes  # ⚠️ 备份 Compositor 启用状态

        # 备份 Workbench 设置（如果需要恢复）
        orig_shading = scene.display.shading.light
        orig_color_type = scene.display.shading.color_type

        tmp_path = os.path.join(self.output_paths["IMAGES"], 'white', f"mask_tmp_{obj_name}.png")
        os.makedirs(os.path.dirname(tmp_path), exist_ok=True)

        try:
            # === ⚠️ 关键修复：禁用 Compositor，避免触发 File Output 节点 ===
            scene.use_nodes = False
            print(f"🔇 已禁用 Compositor（避免覆盖 File Output 节点输出）")

            # === 1. 切换到 Workbench 引擎（极速渲染） ===
            scene.render.engine = 'BLENDER_WORKBENCH'

            # === 2. 配置 Workbench：纯色着色，无光照 ===
            scene.display.shading.light = 'FLAT'  # 平面着色，无光照影响
            scene.display.shading.color_type = 'SINGLE'  # 单色模式
            scene.display.shading.single_color = (1.0, 1.0, 1.0)  # 纯白色

            # === 3. 设置透明背景 & RGBA ===
            scene.render.film_transparent = True
            scene.render.image_settings.color_mode = 'RGBA'

            # === 4. 控制可见性：只显示目标物体 ===
            for o in scene.objects:
                if o.type in {'CAMERA', 'LIGHT'}:
                    o.hide_render = False
                elif o == obj:
                    o.hide_render = False
                elif o.type == 'MESH':
                    o.hide_render = True  # 只隐藏其他 mesh
                else:
                    o.hide_render = False

            # === 5. 渲染 PNG（Workbench 引擎，极速） ===
            scene.render.filepath = tmp_path
            t_start = time.time()
            bpy.ops.render.render(write_still=True)
            t_end = time.time()
            print(f"⚡ Workbench 渲染耗时: {(t_end - t_start)*1000:.1f} ms")

            # === 6. 读取 PNG 的 alpha 通道 ===
            img = bpy.data.images.load(tmp_path, check_existing=True)
            img.reload()

            # 使用 foreach_get 高效读取像素数据
            num_pixels = img.size[0] * img.size[1] * 4  # RGBA
            pixels = np.empty(num_pixels, dtype=np.float32)
            img.pixels.foreach_get(pixels)

            if pixels.size == 0:
                print(f"⚠ render_object_mask_pixels: 图像像素为空, obj={obj_name}")
                return 0

            alpha = pixels[3::4]
            obj_pixels = int(np.count_nonzero(alpha > 1e-4))

            print(f"🔹 物体 {obj_name} 像素 = {obj_pixels} / {total_pixels} ({obj_pixels/total_pixels*100:.2f}%)")

            # 清理临时图像数据
            bpy.data.images.remove(img)

            return obj_pixels

        finally:
            # === 恢复所有状态 ===
            # 恢复 hide_render 状态
            for name, val in orig_hide_render.items():
                obj = bpy.data.objects.get(name)
                if obj is not None:
                    obj.hide_render = val

            # 恢复渲染设置
            scene.render.film_transparent = orig_film_transparent
            scene.render.filepath = orig_filepath
            scene.render.engine = orig_engine  # 恢复渲染引擎（Cycles）
            scene.render.image_settings.color_mode = orig_color_mode
            scene.use_nodes = orig_use_nodes  # ⚠️ 恢复 Compositor

            # 恢复 Workbench 设置
            scene.display.shading.light = orig_shading
            scene.display.shading.color_type = orig_color_type

            # 可选：删除临时图片文件（节省磁盘空间）
            # if os.path.exists(tmp_path):
            #     os.remove(tmp_path)

    # =============================================================
    # === 计算 帆板/部件 像素面积比例（使用纯净真值图）===
    # =============================================================
    def compute_panel_part_area_ratio(self, panel_name: str, part_name: str, idx: int):
        """
        从纯净真值图统计面积比例，避免重复渲染和文件覆盖

        参数:
            panel_name: 帆板物体名称
            part_name: 部件物体名称
            idx: 当前帧索引（用于定位纯净真值图）
        """
        # 构建纯净真值图路径
        clean_image_path = os.path.join(self.output_paths["BW_CLEAN"], f"clean_{idx:04d}.png")

        # 检查纯净真值图是否存在
        if not os.path.exists(clean_image_path):
            print(f"⚠ 纯净真值图不存在，跳过面积统计: {clean_image_path}")
            print(f"💡 提示：请确保启用了 enable_bw_clean 选项")
            return None

        print(f"\n📊 使用纯净真值图统计面积比例: {os.path.basename(clean_image_path)}")

        # 分别统计两个物体的像素（使用临时渲染，不覆盖任何文件）
        panel_pixels = self.render_object_mask_pixels(panel_name)
        part_pixels  = self.render_object_mask_pixels(part_name)

        if panel_pixels <= 0:
            print(f"⚠ 帆板 {panel_name} 像素数为 0，无法计算比例")
            return None

        ratio = part_pixels / panel_pixels
        print("\n=========== 当前帧 2D 投影面积比例 (像素) ===========")
        print(f"帆板 (分母) : {panel_name} 像素 = {panel_pixels}")
        print(f"部件 (分子) : {part_name} 像素 = {part_pixels}")
        print(f"部件占帆板面积比例 = {ratio:.6f}")
        print(f"数据来源: 纯净真值图 (无光效无噪点)")
        print("===================================================\n")

        return panel_pixels, part_pixels, ratio

    # =============================================================
    # 把 bbox 转成 YOLO 一行
    # =============================================================
    def yolo_line(self, box, class_id):
        (x1,y1),(x2,y2) = box
        w,h = x2-x1, y2-y1
        cx,cy = x1+w/2, y1+h/2
        return f"{class_id} {cx:.9f} {cy:.9f} {w:.9f} {h:.9f}\n"

    # =============================================================
    # 计算 main_axis 所有子对象的合并 OBB
    # =============================================================
    def compute_combined_children_obb(self):
        """
        计算 main_axis 所有 MESH 子对象的合并 OBB
        使用缓存的网格子对象列表

        返回:
            dict: OBB 数据结构 {"center": (cx, cy, cz), "axes": [...], "half_lengths": (...)}
        """
        mesh_children = self._get_mesh_children()

        if not mesh_children:
            return self.compute_obb(self.axis)

        # 收集所有子对象包围盒的世界坐标顶点
        all_vertices = []
        for child in mesh_children:
            for corner in child.bound_box:
                world_pos = child.matrix_world @ Vector(corner)
                all_vertices.append(world_pos)

        if not all_vertices:
            print("⚠️ 无有效顶点，使用 main_axis 自身")
            return self.compute_obb(self.axis)

        # 计算总包围盒的几何中心
        center_world = sum(all_vertices, Vector()) / len(all_vertices)

        # 使用 main_axis 的朝向作为 OBB 的轴方向
        mat = self.axis.matrix_world.to_3x3()
        axis_x = mat.col[0].normalized()
        axis_y = mat.col[1].normalized()
        axis_z = mat.col[2].normalized()

        # 计算沿 main_axis 各轴的投影范围（半长度）
        # 将所有顶点转换到 main_axis 的局部坐标系
        axis_inv = self.axis.matrix_world.inverted()
        local_vertices = [axis_inv @ v for v in all_vertices]

        # 计算局部坐标系中的 min/max
        xs = [v.x for v in local_vertices]
        ys = [v.y for v in local_vertices]
        zs = [v.z for v in local_vertices]

        # 边界条件检查
        if not xs or not ys or not zs:
            print("⚠️ 局部坐标列表为空，使用 main_axis 自身")
            return self.compute_obb(self.axis)

        half_x = (max(xs) - min(xs)) / 2.0
        half_y = (max(ys) - min(ys)) / 2.0
        half_z = (max(zs) - min(zs)) / 2.0

        print(f"✅ 计算得到 main_axis 子对象合并 OBB: 中心=({center_world.x:.3f}, {center_world.y:.3f}, {center_world.z:.3f}), "
              f"半长度=({half_x:.3f}, {half_y:.3f}, {half_z:.3f})")

        return {
            "center": (center_world.x, center_world.y, center_world.z),
            "axes": [
                (axis_x.x, axis_x.y, axis_x.z),
                (axis_y.x, axis_y.y, axis_y.z),
                (axis_z.x, axis_z.y, axis_z.z)
            ],
            "half_lengths": (half_x, half_y, half_z)
        }

    # =============================================================
    # 计算物体的 3D OBB (Oriented Bounding Box)
    # =============================================================
    def compute_obb(self, obj):
        """
        计算物体的 3D Oriented Bounding Box
        添加边界条件检查，避免空列表错误

        返回格式:
        {
            "center": (cx, cy, cz),           # 世界坐标系中的中心点
            "axes": [(ux, uy, uz), (vx, vy, vz), (wx, wy, wz)],  # 3个单位正交方向向量（右手系）
            "half_lengths": (ex, ey, ez)      # 沿三个轴的半长度
        }
        """
        # 获取物体的包围盒（8个顶点，局部坐标）
        bbox_corners_local = [Vector(corner) for corner in obj.bound_box]

        # 边界条件检查
        if not bbox_corners_local:
            print(f"⚠️ 对象 {obj.name} 没有包围盒顶点")
            return None

        # 计算局部空间的包围盒中心
        center_local = sum(bbox_corners_local, Vector()) / len(bbox_corners_local)

        # 转换到世界坐标
        center_world = obj.matrix_world @ center_local

        # 提取物体的旋转矩阵（3x3）- 这些是 OBB 的主轴方向
        mat = obj.matrix_world.to_3x3()

        # 归一化得到单位方向向量（右手系）
        axis_x = mat.col[0].normalized()  # X 轴方向（u）
        axis_y = mat.col[1].normalized()  # Y 轴方向（v）
        axis_z = mat.col[2].normalized()  # Z 轴方向（w）

        # 计算包围盒的尺寸（局部空间）
        # 获取局部空间的 min/max
        xs = [c.x for c in bbox_corners_local]
        ys = [c.y for c in bbox_corners_local]
        zs = [c.z for c in bbox_corners_local]

        # 边界条件检查
        if not xs or not ys or not zs:
            print(f"⚠️ 对象 {obj.name} 坐标列表为空")
            return None

        # 计算半长度（应用物体的缩放）
        scale = obj.scale
        half_x = (max(xs) - min(xs)) / 2.0 * abs(scale.x)
        half_y = (max(ys) - min(ys)) / 2.0 * abs(scale.y)
        half_z = (max(zs) - min(zs)) / 2.0 * abs(scale.z)

        return {
            "center": (center_world.x, center_world.y, center_world.z),
            "axes": [
                (axis_x.x, axis_x.y, axis_x.z),
                (axis_y.x, axis_y.y, axis_y.z),
                (axis_z.x, axis_z.y, axis_z.z)
            ],
            "half_lengths": (half_x, half_y, half_z)
        }

    # =============================================================
    # 把 OBB 转成标签字符串
    # =============================================================
    def obb_line(self, obb, class_id):
        """
        将 OBB 数据格式化为标签字符串

        格式: class_id cx cy cz ux uy uz vx vy vz wx wy wz ex ey ez
        """
        center = obb["center"]
        axes = obb["axes"]
        half_lengths = obb["half_lengths"]

        return (f"{class_id} "
                f"{center[0]:.9f} {center[1]:.9f} {center[2]:.9f} "
                f"{axes[0][0]:.9f} {axes[0][1]:.9f} {axes[0][2]:.9f} "
                f"{axes[1][0]:.9f} {axes[1][1]:.9f} {axes[1][2]:.9f} "
                f"{axes[2][0]:.9f} {axes[2][1]:.9f} {axes[2][2]:.9f} "
                f"{half_lengths[0]:.9f} {half_lengths[1]:.9f} {half_lengths[2]:.9f}\n")

    # =============================================================
    # 生成当前帧所有对象的 YOLO 标签文本
    # =============================================================
    def get_labels(self):
        """
        生成 YOLO 格式的标签
        使用 obj_class_mapping 中定义的类别ID，不依赖对象顺序
        """
        deps = bpy.context.evaluated_depsgraph_get()
        cam_eval = self.camera.evaluated_get(deps)

        txt = ""
        bbox_list = []
        # 遍历对象字典：{obj_name: (bpy_obj, class_id)}
        for obj_name, (obj, class_id) in self.objects.items():
            if isinstance(obj, list):
                # 如果对象是列表（多个子对象）
                for o in obj:
                    o_eval = o.evaluated_get(deps)
                    box = self.find_bbox(o_eval, cam_eval)
                    if box:
                        txt += self.yolo_line(box, class_id)
                        bbox_list.append(box)
            else:
                # 单个对象
                o_eval = obj.evaluated_get(deps)
                box = self.find_bbox(o_eval, cam_eval)
                if box:
                    txt += self.yolo_line(box, class_id)
                    bbox_list.append(box)

        if self.enable_global_bbox and bbox_list:
            x1 = min(b[0][0] for b in bbox_list)
            y1 = min(b[0][1] for b in bbox_list)
            x2 = max(b[1][0] for b in bbox_list)
            y2 = max(b[1][1] for b in bbox_list)
            if x1 < x2 and y1 < y2:
                txt += self.yolo_line(((x1, y1), (x2, y2)), self.global_bbox_class_id)

        return txt

    # =============================================================
    # 生成当前帧所有对象的 OBB 标签文本
    # =============================================================
    def get_obb_labels(self):
        """
        生成 OBB 格式的 3D 标签
        使用 obj_class_mapping 中定义的类别ID

        格式: class_id cx cy cz ux uy uz vx vy vz wx wy wz ex ey ez
        """
        txt = ""
        obb_list = []

        # 遍历对象字典：{obj_name: (bpy_obj, class_id)}
        for obj_name, (obj, class_id) in self.objects.items():
            if isinstance(obj, list):
                # 如果对象是列表（多个子对象）
                for o in obj:
                    obb = self.compute_obb(o)
                    txt += self.obb_line(obb, class_id)
                    obb_list.append(obb)
            else:
                # 单个对象
                obb = self.compute_obb(obj)
                txt += self.obb_line(obb, class_id)
                obb_list.append(obb)

        # 如果启用了全局包围盒，计算整体的 OBB
        if self.enable_global_bbox and obb_list:
            # 使用 main_axis 所有子对象的合并 OBB 作为整体卫星包围盒
            global_obb = self.compute_combined_children_obb()
            txt += self.obb_line(global_obb, self.global_bbox_class_id)

        return txt

    # =============================================================
    # 生成2D投影OBB标签（简化版，直接是图像坐标）
    # =============================================================
    def get_obb_labels_2d(self):
        """
        生成2D投影OBB标签（8个角点的图像坐标）

        格式: class_id x1 y1 x2 y2 x3 y3 x4 y4 x5 y5 x6 y6 x7 y7 x8 y8

        优点：
        - 不需要相机参数就能可视化
        - 直接是图片上的像素坐标
        - 保留了3D包围盒的形状和朝向信息
        """
        print(f"🔍 调试 get_obb_labels_2d():")
        print(f"   self.objects 大小: {len(self.objects)}")
        print(f"   self.objects 键: {list(self.objects.keys())}")

        txt = ""
        resolution_x = self.config.get("resolution_x", 1280)
        resolution_y = self.config.get("resolution_y", 1280)

        processed_count = 0
        success_count = 0

        # 遍历对象字典
        for obj_name, (obj, class_id) in self.objects.items():
            if isinstance(obj, list):
                for o in obj:
                    processed_count += 1
                    obb = self.compute_obb(o)
                    corners_2d = self.project_obb_to_2d(obb, resolution_x, resolution_y)
                    if corners_2d is not None:
                        txt += self.obb_2d_line(corners_2d, class_id)
                        success_count += 1
                        print(f"   ✅ {obj_name}[list] -> 2D投影成功")
                    else:
                        print(f"   ❌ {obj_name}[list] -> 2D投影失败 (返回None)")
            else:
                processed_count += 1
                obb = self.compute_obb(obj)
                corners_2d = self.project_obb_to_2d(obb, resolution_x, resolution_y)
                if corners_2d is not None:
                    txt += self.obb_2d_line(corners_2d, class_id)
                    success_count += 1
                    print(f"   ✅ {obj_name} -> 2D投影成功")
                else:
                    print(f"   ❌ {obj_name} -> 2D投影失败 (返回None)")

        # 全局包围盒
        if self.enable_global_bbox:
            processed_count += 1
            global_obb = self.compute_combined_children_obb()
            corners_2d = self.project_obb_to_2d(global_obb, resolution_x, resolution_y)
            if corners_2d is not None:
                txt += self.obb_2d_line(corners_2d, self.global_bbox_class_id)
                success_count += 1
                print(f"   ✅ 全局bbox -> 2D投影成功")
            else:
                print(f"   ❌ 全局bbox -> 2D投影失败 (返回None)")

        print(f"   处理对象数: {processed_count}, 成功: {success_count}")
        print(f"   get_obb_labels_2d() 返回长度: {len(txt)} 字符")

        return txt

    # =============================================================
    # 将OBB的8个角点投影到2D图像坐标
    # =============================================================
    def project_obb_to_2d(self, obb, resolution_x, resolution_y):
        """
        将OBB的8个角点投影到2D图像坐标

        返回: 8个点的(x, y)坐标，如果投影失败返回None
        """
        try:
            # 计算8个角点的世界坐标
            center = Vector(obb['center'])
            axes = [Vector(axis) for axis in obb['axes']]
            half_lengths = obb['half_lengths']

            # 8个顶点的局部坐标
            local_corners = [
                [-1, -1, -1], [+1, -1, -1], [+1, +1, -1], [-1, +1, -1],
                [-1, -1, +1], [+1, -1, +1], [+1, +1, +1], [-1, +1, +1],
            ]

            corners_2d = []
            for local_corner in local_corners:
                # 缩放到实际尺寸
                scaled = Vector([local_corner[i] * half_lengths[i] for i in range(3)])
                # 旋转到世界坐标系
                world_offset = axes[0] * scaled[0] + axes[1] * scaled[1] + axes[2] * scaled[2]
                # 平移到世界位置
                world_pos = center + world_offset

                # 使用Blender的world_to_camera_view进行投影
                ndc = world_to_camera_view(self.scene, self.camera, world_pos)

                # 转换为像素坐标
                x_img = ndc.x * resolution_x
                y_img = (1.0 - ndc.y) * resolution_y  # Y轴翻转

                # 注意：不再检查单个角点是否在相机后面
                # 对于大型OBB，允许部分角点在相机视野外或后方
                # 可视化时会自动裁剪到图像边界
                corners_2d.append((x_img, y_img))

            return corners_2d

        except Exception as e:
            print(f"   ⚠️ project_obb_to_2d 异常: {e}")
            import traceback
            traceback.print_exc()
            return None

    # =============================================================
    # 将2D投影OBB转成标签字符串
    # =============================================================
    def obb_2d_line(self, corners_2d, class_id):
        """
        将8个2D角点格式化为标签字符串

        格式: class_id x1 y1 x2 y2 x3 y3 x4 y4 x5 y5 x6 y6 x7 y7 x8 y8
        """
        line = f"{class_id}"
        for x, y in corners_2d:
            line += f" {x:.6f} {y:.6f}"
        line += "\n"
        return line

    # =============================================================
    # 渲染板块 1: 彩色PNG图像
    # =============================================================
    def render_color_image(self, idx):
        """渲染彩色PNG图像（用于YOLO标注和常规查看）"""
        image_path = os.path.join(self.output_paths["IMAGES"], f"{idx:04d}.png")
        self.scene.render.filepath = image_path
        bpy.ops.render.render(write_still=True)
        print(f"✅ 彩色PNG输出: {self.output_paths['IMAGES']}/{idx:04d}.png")

        # 应用物理准确的传感器噪声（散粒噪声 + 读出噪声）
        self.apply_sensor_noise(image_path)

    # =============================================================
    # 渲染板块 2: 黑白PNG图像
    # =============================================================
    def render_bw_image(self, idx):
        """渲染黑白PNG图像（灰度图）"""
        # 备份颜色模式
        orig_color_mode = self.scene.render.image_settings.color_mode

        # 配置黑白模式
        self.scene.render.image_settings.color_mode = 'BW'
        image_path = os.path.join(self.output_paths["BW"], f"{idx:04d}.png")
        self.scene.render.filepath = image_path
        bpy.ops.render.render(write_still=True)
        print(f"✅ 黑白PNG输出: {self.output_paths['BW']}/{idx:04d}.png")

        # 恢复颜色模式
        self.scene.render.image_settings.color_mode = orig_color_mode

        # 应用物理准确的传感器噪声（散粒噪声 + 读出噪声）
        self.apply_sensor_noise(image_path)

    def render_mask_image(self, idx):
        """
        渲染二值掩码图像（背景黑色，物体纯白色）
        用于实例分割、目标检测等任务的ground truth
        """
        # 备份原始设置
        orig_materials = {}
        orig_world_nodes = None
        orig_use_nodes = False
        orig_film_transparent = self.scene.render.film_transparent
        orig_use_compositing = self.scene.use_nodes  # 备份合成器状态

        try:
            # 0. 禁用合成器（关键！避免光效等后处理影响掩码）
            self.scene.use_nodes = False

            # 1. 备份并替换所有物体的材质为纯白发光材质
            white_emission = bpy.data.materials.get("_TempWhiteMask")
            if not white_emission:
                white_emission = bpy.data.materials.new(name="_TempWhiteMask")
                white_emission.use_nodes = True
                nodes = white_emission.node_tree.nodes
                nodes.clear()
                # 创建发光节点（纯白色，无需光照）
                emission = nodes.new('ShaderNodeEmission')
                emission.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
                emission.inputs['Strength'].default_value = 1.0
                output = nodes.new('ShaderNodeOutputMaterial')
                white_emission.node_tree.links.new(emission.outputs['Emission'], output.inputs['Surface'])

            # 替换所有可见物体的材质
            for obj in self.scene.objects:
                if obj.type == 'MESH' and not obj.hide_render:
                    # 备份原材质
                    orig_materials[obj.name] = obj.data.materials[:] if obj.data.materials else []
                    # 清空并设置为白色发光
                    obj.data.materials.clear()
                    obj.data.materials.append(white_emission)

            # 2. 设置背景为纯黑
            if self.scene.world:
                orig_use_nodes = self.scene.world.use_nodes
                if self.scene.world.use_nodes and self.scene.world.node_tree:
                    # 备份原节点
                    orig_world_nodes = self.scene.world.node_tree.nodes[:]

                self.scene.world.use_nodes = True
                world_tree = self.scene.world.node_tree
                world_tree.nodes.clear()

                bg_node = world_tree.nodes.new('ShaderNodeBackground')
                bg_node.inputs['Color'].default_value = (0.0, 0.0, 0.0, 1.0)
                bg_node.inputs['Strength'].default_value = 0.0
                output_node = world_tree.nodes.new('ShaderNodeOutputWorld')
                world_tree.links.new(bg_node.outputs['Background'], output_node.inputs['Surface'])

            # 3. 设置透明背景为黑色
            self.scene.render.film_transparent = False

            # 4. 渲染掩码图
            image_path = os.path.join(self.output_paths["MASK"], f"{idx:04d}.png")
            self.scene.render.filepath = image_path
            self.scene.render.image_settings.color_mode = 'BW'  # 使用黑白模式节省空间
            bpy.ops.render.render(write_still=True)
            print(f"✅ 掩码图输出: {self.output_paths['MASK']}/{idx:04d}.png")

        finally:
            # 5. 恢复合成器状态
            self.scene.use_nodes = orig_use_compositing

            # 6. 恢复所有原始材质
            for obj_name, materials in orig_materials.items():
                obj = bpy.data.objects.get(obj_name)
                if obj and obj.data:
                    obj.data.materials.clear()
                    for mat in materials:
                        obj.data.materials.append(mat)

            # 7. 恢复背景设置
            self.scene.render.film_transparent = orig_film_transparent

            # 恢复世界环境（不恢复节点，因为其他渲染方法会重新设置）
            if self.scene.world:
                self.scene.world.use_nodes = orig_use_nodes

            # 8. 清理临时材质（保留以便重用）
            # bpy.data.materials.remove(white_emission) # 不删除，下次渲染可重用

    # =============================================================
    # NumPy后处理：应用物理准确的传感器噪声
    # =============================================================
    def apply_sensor_noise(self, image_path):
        """
        对渲染完成的图像应用物理准确的传感器噪声模型

        噪声模型：
        1. 散粒噪声 (Shot Noise) - 泊松分布，与像素亮度成正比
           - 标准差 = sqrt(signal) * shot_noise_scale
           - 模拟光子到达传感器的随机性

        2. 读出噪声 (Read Noise) - 高斯分布，固定值
           - 标准差 = read_noise_std
           - 模拟电子电路（ADC、放大器）的噪声

        参数:
            image_path: 要处理的图像路径（假设文件已存在）
        """
        if not self.sensor_noise_enabled:
            return

        try:
            # 1. 读取图像
            img = bpy.data.images.load(image_path, check_existing=False)
            img.reload()

            # 获取图像尺寸
            width = img.size[0]
            height = img.size[1]
            num_pixels = width * height * 4  # RGBA

            # 使用 foreach_get 高效读取像素数据
            pixels = np.empty(num_pixels, dtype=np.float32)
            img.pixels.foreach_get(pixels)

            # 重塑为 (height, width, 4)
            pixels = pixels.reshape((height, width, 4))

            # 2. 提取RGB通道（忽略Alpha）
            rgb = pixels[:, :, :3].copy()

            # 3. 应用散粒噪声（Shot Noise - 泊松分布）
            # 散粒噪声的标准差与信号强度的平方根成正比
            # 使用真正的泊松分布，确保物理准确性和亮度保持

            # 将图像信号归一化到光子计数（假设最大信号对应 max_photons）
            # shot_noise_scale 控制噪声强度，值越大噪声越明显
            max_photons = 1000.0 / (self.shot_noise_scale + 1e-6)  # 动态调整光子数

            # 防止负值
            rgb_signal = np.maximum(rgb, 0.0)

            # 转换为光子计数
            photon_counts = rgb_signal * max_photons

            # 应用泊松噪声（真正的散粒噪声）
            # 注意：np.random.poisson 输入参数必须 >= 0
            noisy_photons = np.random.poisson(photon_counts)

            # 转换回归一化强度 [0, 1]
            rgb_with_shot_noise = noisy_photons / max_photons

            # 4. 应用读出噪声（Read Noise - 高斯分布）
            # 读出噪声与信号强度无关，是一个固定的噪声底
            read_noise = np.random.randn(height, width, 3) * self.read_noise_std

            # 5. 合并噪声到图像
            rgb_noisy = rgb_with_shot_noise + read_noise

            # 6. 添加热像素（可选）
            if self.hot_pixels and self.hot_pixels_amount > 0:
                num_hot_pixels = int(width * height * self.hot_pixels_amount)
                # 随机选择热像素位置
                hot_y = np.random.randint(0, height, num_hot_pixels)
                hot_x = np.random.randint(0, width, num_hot_pixels)
                # 将热像素设为白色（1.0）
                rgb_noisy[hot_y, hot_x, :] = 1.0

            # 7. 裁剪到有效范围 [0, 1]
            rgb_noisy = np.clip(rgb_noisy, 0.0, 1.0)

            # 8. 将处理后的RGB放回像素数组
            pixels[:, :, :3] = rgb_noisy

            # 9. 使用 foreach_set 高效更新图像像素
            pixels_flat = pixels.flatten()
            img.pixels.foreach_set(pixels_flat)

            # 10. 保存图像（覆盖原文件）
            img.save_render(image_path)

            # 清理图像数据块
            bpy.data.images.remove(img)

            print(f"✅ 已应用传感器噪声: {os.path.basename(image_path)}")

        except Exception as e:
            print(f"⚠️ 噪声处理失败: {e}")

    # =============================================================
    # 渲染板块 3: EXR HDR图像
    # =============================================================
    def render_exr_image(self, idx):
        """渲染OpenEXR高动态范围图像（32-bit Float HDR）"""
        # 备份渲染设置
        orig_format = self.scene.render.image_settings.file_format
        orig_color_mode = self.scene.render.image_settings.color_mode
        orig_color_depth = self.scene.render.image_settings.color_depth
        orig_codec = self.scene.render.image_settings.exr_codec

        # 配置EXR输出
        self.scene.render.image_settings.file_format = 'OPEN_EXR'
        self.scene.render.image_settings.color_mode = 'RGB'
        self.scene.render.image_settings.color_depth = '32'  # 32位浮点
        self.scene.render.image_settings.exr_codec = 'ZIP'   # ZIP压缩

        # 渲染EXR
        self.scene.render.filepath = os.path.join(self.output_paths["EXR"], f"{idx:04d}.exr")
        bpy.ops.render.render(write_still=True)
        print(f"✅ EXR HDR输出: {self.output_paths['EXR']}/{idx:04d}.exr (32-bit Float)")

        # 恢复渲染设置
        self.scene.render.image_settings.file_format = orig_format
        self.scene.render.image_settings.color_mode = orig_color_mode
        self.scene.render.image_settings.color_depth = orig_color_depth
        self.scene.render.image_settings.exr_codec = orig_codec

    # =============================================================
    # 渲染板块 4: YOLO标签
    # =============================================================
    def render_labels(self, idx):
        """生成YOLO格式的bbox标签文件"""
        with open(os.path.join(self.output_paths["LABELS"], f"{idx:04d}.txt"), "w") as f:
            f.write(self.get_labels())
        print(f"✅ YOLO标签输出: {self.output_paths['LABELS']}/{idx:04d}.txt")

    # =============================================================
    # 渲染板块 4.5: OBB 3D标签
    # =============================================================
    def render_obb_labels(self, idx):
        """生成OBB格式的3D标签文件，同时保存相机参数"""
        # 🔍 调试：检查self.objects状态
        print(f"\n🔍 调试 render_obb_labels (帧{idx}):")
        print(f"   self.objects 类型: {type(self.objects)}")
        print(f"   self.objects 大小: {len(self.objects)}")
        if len(self.objects) > 0:
            print(f"   self.objects 键: {list(self.objects.keys())}")
        else:
            print(f"   ❌ self.objects 为空！这就是OBB文件为空的原因")

        # 保存3D OBB标签（世界坐标）
        obb_content = self.get_obb_labels()
        print(f"   get_obb_labels() 返回长度: {len(obb_content)} 字符")

        with open(os.path.join(self.output_paths["LABELS_OBB"], f"{idx:04d}.txt"), "w") as f:
            f.write(obb_content)

        # 根据配置决定是否生成2D投影OBB标签
        if self.config.get("enable_obb_2d", False):
            obb_2d_dir = os.path.join(os.path.dirname(self.output_paths["LABELS_OBB"]), "Labels_OBB_2D")
            os.makedirs(obb_2d_dir, exist_ok=True)
            with open(os.path.join(obb_2d_dir, f"{idx:04d}.txt"), "w") as f:
                f.write(self.get_obb_labels_2d())
            print(f"✅ OBB 2D标签输出: {obb_2d_dir}/{idx:04d}.txt")

        # 保存相机参数到JSON文件（用于准确的可视化）
        camera_info = {
            "frame_id": idx,
            "camera_location": list(self.camera.location),
            "camera_rotation_euler": list(self.camera.rotation_euler),
            "camera_matrix_world": [list(row) for row in self.camera.matrix_world],
            "fov": self.config.get("FOV", 60),
            "resolution_x": self.config.get("resolution_x", 1280),
            "resolution_y": self.config.get("resolution_y", 1280),
            "sensor_width": self.camera.data.sensor_width,
            "sensor_height": self.camera.data.sensor_height,
            "lens": self.camera.data.lens,
        }

        camera_json_path = os.path.join(self.output_paths["LABELS_OBB"], f"{idx:04d}_camera.json")
        with open(camera_json_path, "w") as f:
            json.dump(camera_info, f, indent=4)

        print(f"✅ OBB 3D标签输出: {self.output_paths['LABELS_OBB']}/{idx:04d}.txt")
        print(f"✅ 相机参数输出: {camera_json_path}")

    # =============================================================
    # 渲染板块 5: 面积比例统计
    # =============================================================
    def render_area_ratio(self, idx):
        """
        计算帆板和部件的像素面积比例，并保存到CSV

        新方法：使用纯净真值图统计，避免重复渲染和文件覆盖
        """
        result = self.compute_panel_part_area_ratio(PANEL_NAME, PART_NAME, idx)

        if result is not None:
            panel_px, part_px, ratio = result

            csv_path = os.path.join(self.output_paths["CSV"], "area_ratio.csv")
            os.makedirs(self.output_paths["CSV"], exist_ok=True)

            # 第一帧时写表头
            write_header = (idx == 1 and (not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0))

            # 追加写入CSV
            with open(csv_path, "a", encoding="utf-8") as f:
                if write_header:
                    f.write("frame,panel_pixels,part_pixels,ratio\n")
                f.write(f"{idx},{panel_px},{part_px},{ratio}\n")

            print(f"✅ 面积比例输出: {csv_path}")
        else:
            print(f"⚠️ 第 {idx} 帧面积统计失败（可能缺少纯净真值图）")

    def save_pose_data(self, idx, fidx):
        """
        保存当前帧的位置和姿态信息到CSV

        参数:
            idx: 输出文件索引
            fidx: 数据帧索引
        """
        csv_path = os.path.join(self.output_paths["CSV"], "pose_data.csv")
        os.makedirs(self.output_paths["CSV"], exist_ok=True)

        # 获取目标位置和姿态
        tgt_pos = self.axis.location
        tgt_rot_mode = self.axis.rotation_mode

        # 根据旋转模式获取姿态
        if tgt_rot_mode == 'QUATERNION':
            tgt_rot = self.axis.rotation_quaternion
            rot_w, rot_x, rot_y, rot_z = tgt_rot.w, tgt_rot.x, tgt_rot.y, tgt_rot.z
            rot_type = "quaternion"
        else:
            tgt_rot = self.axis.rotation_euler
            rot_x, rot_y, rot_z = tgt_rot.x, tgt_rot.y, tgt_rot.z
            rot_w = 0.0  # 欧拉角模式下不使用w
            rot_type = "euler"

        # 获取相机位置
        cam_pos = self.camera.location

        # 第一帧时写表头
        write_header = (idx == 1 and (not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0))

        # 追加写入CSV
        with open(csv_path, "a", encoding="utf-8") as f:
            if write_header:
                f.write("frame,data_frame,rotation_type,")
                f.write("tgt_pos_x,tgt_pos_y,tgt_pos_z,")
                f.write("tgt_rot_x,tgt_rot_y,tgt_rot_z,tgt_rot_w,")
                f.write("cam_pos_x,cam_pos_y,cam_pos_z\n")

            f.write(f"{idx},{fidx},{rot_type},")
            f.write(f"{tgt_pos.x:.6f},{tgt_pos.y:.6f},{tgt_pos.z:.6f},")
            f.write(f"{rot_x:.6f},{rot_y:.6f},{rot_z:.6f},{rot_w:.6f},")
            f.write(f"{cam_pos.x:.6f},{cam_pos.y:.6f},{cam_pos.z:.6f}\n")

        print(f"✅ 位置姿态数据输出: {csv_path}")
        print(f"   目标位置: ({tgt_pos.x:.3f}, {tgt_pos.y:.3f}, {tgt_pos.z:.3f})")
        print(f"   相机位置: ({cam_pos.x:.3f}, {cam_pos.y:.3f}, {cam_pos.z:.3f})")
        print(f"   姿态模式: {rot_type}")

    # =============================================================
    # 辅助方法：统一的输出图像处理
    # =============================================================
    def _process_output_images(self, output_type, subdir_name):
        """
        统一的输出图像处理方法

        参数:
            output_type: 输出类型描述（如 "彩色"、"黑白"）
            subdir_name: 子目录名称（如 "Data_Real"、"Data_BW"）

        返回:
            list: 图像路径列表，如果目录不存在或为空则返回空列表
        """
        output_dir = Path(self.config["output_dir"])
        image_dir = output_dir / subdir_name

        if not image_dir.exists():
            return []

        images = sorted(image_dir.glob("*.png"))
        if not images:
            return []

        print(f"\n📸 评估{output_type}图像 ({len(images)} 张)...")
        return images

    # =============================================================
    # 主渲染函数（调度各个板块）
    # =============================================================
    def render(self, idx, fidx,
               enable_color=True,
               enable_bw=True,
               enable_mask=False,
               enable_exr=True,
               enable_labels=True,
               enable_obb=False,
               enable_area_ratio=False,
               enable_pose_data=False):
        """
        主渲染方法，可选择性启用各个输出板块

        参数:
            idx: 输出文件索引
            fidx: 数据帧索引
            enable_color: 是否渲染彩色PNG（默认True）
            enable_bw: 是否渲染黑白PNG（默认True）
            enable_mask: 是否渲染二值掩码（背景黑色，物体纯白）（默认False）
            enable_exr: 是否渲染EXR HDR（默认True）
            enable_labels: 是否生成YOLO标签（默认True）
            enable_obb: 是否生成OBB 3D标签（默认False）
            enable_area_ratio: 是否计算面积比例（默认False）
            enable_pose_data: 是否保存位置姿态数据（默认False）
        """
        print(f"\n{'='*60}")
        print(f"🎬 渲染帧 {idx} (数据帧 {fidx})")
        print(f"{'='*60}")

        # === 调试：检查 self.objects 状态 ===
        print(f"🔍 调试 render() 开始:")
        print(f"   self.objects 大小: {len(self.objects)}")
        print(f"   self.objects 键: {list(self.objects.keys())}")
        if len(self.objects) == 0:
            print(f"   ❌ self.objects 为空！")
            print(f"   self.obj_class_mapping: {self.obj_class_mapping}")

        # === 生成本帧的随机参数 ===
        self._generate_random_params_for_frame()

        # ⚠️ 关键修复：设置场景当前帧号（File Output 节点需要）
        self.scene.frame_set(idx)
        print(f"📍 场景帧号设置为: {idx}")

        if enable_color:
            self.render_color_image(idx)

        if enable_bw:
            self.render_bw_image(idx)

        if enable_mask:
            self.render_mask_image(idx)

        if enable_exr:
            self.render_exr_image(idx)

        if enable_labels:
            self.render_labels(idx)

        if enable_obb:
            self.render_obb_labels(idx)

        if enable_area_ratio:
            self.render_area_ratio(idx)

        if enable_pose_data:
            self.save_pose_data(idx, fidx)

        print(f"{'='*60}\n")

    # =============================================================
    # 主循环
    # =============================================================
    def run(self):
        """
        主渲染循环
        所有参数从 self.config 读取
        """
        # 从配置读取参数
        num_frames = self.config["NUM"]
        start_frame = self.config["START"]
        step = self.config["STEP"]
        enable_color = self.config["enable_color"]
        enable_bw = self.config["enable_bw"]
        enable_mask = self.config.get("enable_mask", False)
        enable_exr = self.config["enable_exr"]
        enable_labels = self.config["enable_labels"]
        enable_obb = self.config.get("enable_obb", False)
        enable_area_ratio = self.config["enable_area_ratio"]
        enable_pose_data = self.config.get("enable_pose_data", False)

        print(f"\n📋 渲染配置:")
        print(f"   彩色PNG: {'✅' if enable_color else '❌'}")
        print(f"   黑白PNG: {'✅' if enable_bw else '❌'}")
        print(f"   二值掩码: {'✅' if enable_mask else '❌'}")
        print(f"   纯净真值图: {'✅' if self.config.get('enable_bw_clean', False) else '❌'}")
        print(f"   EXR HDR: {'✅' if enable_exr else '❌'}")
        print(f"   YOLO标签: {'✅' if enable_labels else '❌'}")
        print(f"   OBB 3D标签: {'✅' if enable_obb else '❌'}")
        print(f"   面积比例: {'✅' if enable_area_ratio else '❌'}")
        print(f"   位置姿态数据: {'✅' if enable_pose_data else '❌'}\n")

        # ========== 初始化材料老化系统 ==========
        aging_simulator = MaterialAgingSimulator(self.config)

        # 如果启用材料老化，准备克隆材质（一次性）
        if self.config.get('enable_material_aging', False):
            aging_simulator.clone_materials_for_objects(bpy.data.objects)

        # ========== 开始渲染循环 ==========
        import time
        start_time = time.time()

        try:
            for i in range(num_frames):
                fi = start_frame + i * step

                obs = self.obs_data.iloc[fi]
                tgt = self.tgt_data.iloc[fi]

                self.update_target(tgt)
                self.update_camera(obs, tgt)

                # 应用材料老化到克隆材质
                if self.config.get('enable_material_aging', False):
                    aging_simulator.apply_aging_to_cloned_materials(bpy.data.objects)

                self.render(i+1, fi,
                           enable_color=enable_color,
                           enable_bw=enable_bw,
                           enable_mask=enable_mask,
                           enable_exr=enable_exr,
                           enable_labels=enable_labels,
                           enable_obb=enable_obb,
                           enable_area_ratio=enable_area_ratio,
                           enable_pose_data=enable_pose_data)

                # 恢复原始材质
                if self.config.get('enable_material_aging', False):
                    aging_simulator.restore_original_materials(bpy.data.objects)

        except Exception as e:
            print(f"\n❌ 渲染过程中发生错误:")
            print(f"   错误类型: {type(e).__name__}")
            print(f"   错误信息: {e}")
            print(f"   当前帧: {i+1}/{num_frames} (数据帧 {fi})")
            import traceback
            traceback.print_exc()
            raise  # 重新抛出异常，让调用者知道发生了错误
        finally:
            # 确保即使出错也能清理资源
            if self.config.get('enable_material_aging', False):
                aging_simulator.cleanup()

        # ========== 渲染完成统计 ==========
        end_time = time.time()
        total_time = end_time - start_time
        avg_time_per_frame = self._safe_divide(total_time, num_frames, 0)
        print(f"\n✅ 渲染完成！")
        print(f"⏱️ 总耗时: {total_time/60:.2f} 分钟 ({total_time:.1f} 秒)")
        print(f"⏱️ 平均每帧: {avg_time_per_frame:.1f} 秒")
        print(f"🎬 总帧数: {num_frames} 帧\n")

        # ========== 清理缓存 ==========
        # 清理相机投影缓存，释放内存
        if hasattr(self, '_camera_projection_cache'):
            cache_size = len(self._camera_projection_cache)
            self._camera_projection_cache.clear()
            print(f"🧹 已清理相机投影缓存 ({cache_size} 帧)")

        # ========== 图像质量评估 ==========
        if config.get('enable_quality_assessment', False):
            print("\n" + "="*60)
            print("📊 开始图像质量评估...")
            print("="*60)
            try:
                from quality_assessment import generate_quality_report, batch_analyze_renders
                from PIL import Image

                # 获取输出目录
                output_dir = Path(config["output_dir"])

                # 评估彩色图像
                quality_reports = []
                if enable_color:
                    color_images = self._process_output_images("彩色", "Data_Real")
                    for img_path in color_images:
                        img_array = np.array(Image.open(img_path))
                        report = generate_quality_report(img_array, img_name=img_path.name)
                        quality_reports.append(report)

                        # 提取关键指标并打印
                        snr_db = report.get('snr_analysis', {}).get('snr_db', 0)
                        noise_level = report.get('noise_analysis', {}).get('estimated_noise_level', 0)
                        print(f"  ✓ {img_path.name}: SNR={snr_db:.2f}dB, Noise={noise_level:.4f}")

                # 评估黑白图像
                if enable_bw:
                    bw_images = self._process_output_images("黑白", "Data_BW")
                    for img_path in bw_images:
                        img_array = np.array(Image.open(img_path))
                        report = generate_quality_report(img_array, img_name=img_path.name)
                        quality_reports.append(report)

                        # 提取关键指标并打印
                        snr_db = report.get('snr_analysis', {}).get('snr_db', 0)
                        noise_level = report.get('noise_analysis', {}).get('estimated_noise_level', 0)
                        print(f"  ✓ {img_path.name}: SNR={snr_db:.2f}dB, Noise={noise_level:.4f}")

                # 批量分析并生成汇总报告
                print(f"\n📊 生成批量分析报告...")
                summary = batch_analyze_renders(output_dir)

                # 保存质量评估报告（合并批量分析和单独报告）
                quality_report_path = output_dir / "quality_assessment_report.json"
                complete_summary = {
                    'batch_analysis': summary,
                    'individual_reports': quality_reports
                }
                with open(quality_report_path, 'w', encoding='utf-8') as f:
                    json.dump(complete_summary, f, indent=4, ensure_ascii=False)

                print(f"✅ 质量评估完成！报告已保存到: {quality_report_path}")

            except ImportError as e:
                print(f"⚠️ 无法导入质量评估模块: {e}")
                print(f"   请确保 quality_assessment.py 在同一目录下")
            except Exception as e:
                print(f"❌ 质量评估失败: {e}")
                import traceback
                traceback.print_exc()

        # ========== 科学数据导出 ==========
        if config.get('enable_scientific_export', False):
            print("\n" + "="*60)
            print("📤 开始科学数据导出...")
            print("="*60)
            try:
                from scientific_export import ScientificDataExporter

                # 获取输出目录
                output_dir = Path(config["output_dir"])

                # 确定导出目录
                export_dir = config.get('export_output_dir', '')
                if not export_dir:
                    export_dir = output_dir / "scientific_data"
                else:
                    export_dir = Path(export_dir)

                export_dir.mkdir(parents=True, exist_ok=True)

                # 创建导出器
                exporter = ScientificDataExporter(str(export_dir))

                # 准备渲染参数数据
                render_params = {
                    'resolution_x': config.get('resolution_x', 1280),
                    'resolution_y': config.get('resolution_y', 1280),
                    'samples': config.get('samples', 256),
                    'fov': config.get('FOV', 60),
                    'light_energy': config.get('LIGHT_ENERGY', 0),
                    'exposure': config.get('exposure', 0.0),
                    'num_frames': num_frames,
                    'total_time_seconds': total_time,
                    'avg_time_per_frame': avg_time_per_frame,
                    'enable_denoising': config.get('enable_denoising', True),
                    'enable_motion_blur': config.get('enable_motion_blur', False),
                    'enable_glare': config.get('enable_glare1', False),
                    'enable_material_aging': config.get('enable_material_aging', False),
                }

                # 如果有质量评估数据，加载它
                quality_data = {}
                quality_report_path = output_dir / "quality_assessment_report.json"
                if quality_report_path.exists():
                    try:
                        with open(quality_report_path, 'r', encoding='utf-8') as f:
                            quality_data = json.load(f)
                    except:
                        pass

                # 导出格式
                export_formats = config.get('export_formats', ['csv', 'json'])

                # 导出CSV
                if 'csv' in export_formats:
                    csv_path = exporter.export_render_params_csv(render_params)
                    print(f"✅ CSV导出完成: {csv_path}")

                    if quality_data:
                        quality_csv_path = exporter.export_quality_metrics_csv(quality_data)
                        print(f"✅ 质量指标CSV导出完成: {quality_csv_path}")

                # 导出JSON
                if 'json' in export_formats:
                    json_path = exporter.export_render_params_json(render_params, 'render_parameters.json')
                    print(f"✅ JSON导出完成: {json_path}")

                print(f"✅ 科学数据导出完成！导出目录: {export_dir}")

            except ImportError as e:
                print(f"⚠️ 无法导入科学数据导出模块: {e}")
                print(f"   请确保 scientific_export.py 在同一目录下")
            except Exception as e:
                print(f"❌ 科学数据导出失败: {e}")
                import traceback
                traceback.print_exc()




if __name__=="__main__":
    config = load_config_from_file()
    R = RealOrbitFOVRender(config)
    R.run()

    
