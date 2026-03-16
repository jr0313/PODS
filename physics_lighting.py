"""
物理准确的光照计算模块
Physical Accurate Lighting Module for Satellite Rendering

基于真实物理定律计算太阳光照和地球反射光
- 太阳常数：1361 W/m² (at 1 AU)
- 距离平方反比定律
- 地球反照率：0.3 (平均值)
- 大气衰减模型

作者: 卫星渲染系统
版本: 2.0
"""

import math
import numpy as np
from typing import Dict, Tuple, Optional


class PhysicsLighting:
    """物理准确的光照计算器"""

    # 物理常数
    SOLAR_CONSTANT = 1361.0  # W/m² at 1 AU (太阳常数)
    AU_TO_METERS = 1.496e11  # 天文单位转米
    EARTH_RADIUS = 6371000.0  # 地球半径（米）
    EARTH_ALBEDO = 0.30  # 地球平均反照率

    # Blender 光照强度转换因子（经验值，需要根据场景调整）
    BLENDER_INTENSITY_SCALE = 1.0  # Blender内部单位到W/m²的缩放

    def __init__(self, sun_distance_au: float = 1.0):
        """
        初始化光照计算器

        Args:
            sun_distance_au: 太阳距离（天文单位），默认1 AU（地球轨道）
        """
        self.sun_distance_au = sun_distance_au
        self.sun_distance_m = sun_distance_au * self.AU_TO_METERS

    def calculate_solar_irradiance(self, distance_au: Optional[float] = None) -> float:
        """
        计算给定距离处的太阳辐照度（W/m²）
        使用距离平方反比定律

        Args:
            distance_au: 距离太阳的距离（天文单位），默认使用初始化时的距离

        Returns:
            太阳辐照度（W/m²）
        """
        if distance_au is None:
            distance_au = self.sun_distance_au

        # 距离平方反比定律
        irradiance = self.SOLAR_CONSTANT / (distance_au ** 2)
        return irradiance

    def calculate_sun_intensity_blender(self, distance_au: Optional[float] = None) -> float:
        """
        计算Blender中太阳光源的强度值

        Args:
            distance_au: 距离太阳的距离（天文单位）

        Returns:
            Blender光源强度值
        """
        irradiance = self.calculate_solar_irradiance(distance_au)
        # 转换为Blender内部单位
        blender_intensity = irradiance * self.BLENDER_INTENSITY_SCALE
        return blender_intensity

    def calculate_earth_reflection(
        self,
        orbit_altitude_km: float,
        sun_angle_deg: float = 0.0,
        albedo: Optional[float] = None
    ) -> Dict[str, float]:
        """
        计算地球反射光（Earth Shine）的参数

        物理模型：
        地球作为漫反射体（Lambertian reflector）接收太阳光并向各方向反射。
        到达卫星的照度 = (地球表面亮度) × (地球对卫星的立体角)
        其中地球表面亮度 = (太阳辐照度 × 反照率 × cos(入射角)) / π

        Args:
            orbit_altitude_km: 卫星轨道高度（公里）
            sun_angle_deg: 太阳入射角（度），0度为正对太阳
            albedo: 地球反照率，默认使用平均值0.3

        Returns:
            字典包含：
            - intensity: 反射光照度（W/m²）
            - blender_intensity: Blender光源强度值
            - distance_m: 光源到卫星的距离（米）
            - solid_angle: 地球张角（立体角，steradians）
        """
        if albedo is None:
            albedo = self.EARTH_ALBEDO

        # 轨道半径（从地心算起）
        orbit_radius_m = (self.EARTH_RADIUS + orbit_altitude_km * 1000)

        # 地球对卫星的张角（立体角）
        # Ω = 2π(1 - cos(θ)), 其中 θ = arcsin(R_earth / r_orbit)
        # 这表示从卫星的视角看，地球占据的球面立体角
        sin_half_angle = self.EARTH_RADIUS / orbit_radius_m
        if sin_half_angle > 1.0:
            sin_half_angle = 1.0  # 防止数值误差
        half_angle = math.asin(sin_half_angle)
        solid_angle = 2 * math.pi * (1 - math.cos(half_angle))

        # 太阳辐照度（在地球轨道处）
        solar_irradiance = self.calculate_solar_irradiance(1.0)

        # 考虑太阳入射角的余弦定律
        sun_angle_rad = math.radians(sun_angle_deg)
        cos_sun_angle = math.cos(sun_angle_rad)
        if cos_sun_angle < 0:
            cos_sun_angle = 0  # 地球背阴面不反光

        # ====== 正确的物理模型 ======
        # 第1步：计算地球表面的平均亮度（假设完美漫反射体 Lambertian surface）
        # L = (E_sun × ρ × cos(θ)) / π, 单位: W/(m²·sr)
        earth_surface_luminance = (solar_irradiance * albedo * cos_sun_angle) / math.pi

        # 第2步：计算到达卫星的照度
        # E = L × Ω, 其中 Ω 是地球对卫星的立体角
        # 单位: W/m²
        earth_reflected = earth_surface_luminance * solid_angle

        # 转换为Blender强度
        blender_intensity = earth_reflected * self.BLENDER_INTENSITY_SCALE * 50  # 额外放大因子

        # 光源位置：放在地球表面（或中心，因为在Blender中是点光源）
        # 使用地球半径作为光源距离
        light_distance_m = self.EARTH_RADIUS

        return {
            'intensity': earth_reflected,
            'blender_intensity': blender_intensity,
            'distance_m': light_distance_m,
            'solid_angle': solid_angle,
            'orbit_radius_m': orbit_radius_m
        }

    def calculate_optimal_exposure(
        self,
        orbit_altitude_km: float,
        sun_angle_deg: float = 0.0,
        target_brightness: float = 0.5
    ) -> float:
        """
        计算最佳曝光补偿值

        Args:
            orbit_altitude_km: 轨道高度（公里）
            sun_angle_deg: 太阳角度（度）
            target_brightness: 目标亮度（0-1），0.5为中等亮度

        Returns:
            曝光补偿值（EV）
        """
        # 计算场景总光照
        sun_irradiance = self.calculate_solar_irradiance()
        earth_reflection = self.calculate_earth_reflection(orbit_altitude_km, sun_angle_deg)
        total_irradiance = sun_irradiance + earth_reflection['intensity']

        # 将辐照度映射到曝光值（简化模型）
        # EV = log2(Irradiance / Reference)
        reference_irradiance = 1000.0  # W/m²（参考值）
        ev = math.log2(total_irradiance / reference_irradiance)

        # 根据目标亮度调整
        target_ev = math.log2(target_brightness / 0.5)  # 0.5为基准
        exposure_compensation = target_ev - ev

        return exposure_compensation

    def get_sun_angular_diameter(self) -> float:
        """
        计算太阳的角直径（度）
        真实太阳角直径约为0.53度

        Returns:
            太阳角直径（度）
        """
        # 太阳半径：696,000 km
        sun_radius_m = 6.96e8
        # 太阳距离（使用当前设置）
        sun_distance_m = self.sun_distance_m
        # 角直径 = 2 × arctan(R / d)
        angular_diameter_rad = 2 * math.atan(sun_radius_m / sun_distance_m)
        angular_diameter_deg = math.degrees(angular_diameter_rad)
        return angular_diameter_deg

    def get_sun_angle_blender(self) -> float:
        """
        计算Blender Sun光源的角度参数（弧度）

        Returns:
            Sun光源angle参数（弧度）
        """
        angular_diameter_deg = self.get_sun_angular_diameter()
        # 转换为弧度
        angle_rad = math.radians(angular_diameter_deg)
        return angle_rad

    @staticmethod
    def estimate_orbit_altitude_from_period(period_minutes: float) -> float:
        """
        从轨道周期估算轨道高度（使用开普勒第三定律）

        Args:
            period_minutes: 轨道周期（分钟）

        Returns:
            轨道高度（公里）
        """
        # 开普勒第三定律：T² = (4π²/GM) × a³
        # G = 6.674e-11 m³/(kg·s²)
        # M_earth = 5.972e24 kg
        GM = 3.986004418e14  # m³/s² (地球标准重力参数)

        period_seconds = period_minutes * 60
        # a³ = (GM × T²) / (4π²)
        semi_major_axis_m = ((GM * period_seconds ** 2) / (4 * math.pi ** 2)) ** (1/3)

        # 轨道高度 = 半长轴 - 地球半径
        altitude_m = semi_major_axis_m - PhysicsLighting.EARTH_RADIUS
        altitude_km = altitude_m / 1000

        return altitude_km

    def generate_lighting_report(
        self,
        orbit_altitude_km: float,
        sun_angle_deg: float = 0.0
    ) -> str:
        """
        生成光照参数报告（用于日志输出）

        Args:
            orbit_altitude_km: 轨道高度（公里）
            sun_angle_deg: 太阳角度（度）

        Returns:
            格式化的报告字符串
        """
        sun_irradiance = self.calculate_solar_irradiance()
        sun_intensity = self.calculate_sun_intensity_blender()
        earth_params = self.calculate_earth_reflection(orbit_altitude_km, sun_angle_deg)
        sun_angular_dia = self.get_sun_angular_diameter()
        exposure = self.calculate_optimal_exposure(orbit_altitude_km, sun_angle_deg)

        report = f"""
╔══════════════════════════════════════════════════════════════╗
║          物理光照计算报告 (Physics Lighting Report)          ║
╚══════════════════════════════════════════════════════════════╝

【太阳光照】
  • 太阳距离: {self.sun_distance_au:.3f} AU ({self.sun_distance_m/1e9:.3f} × 10⁹ m)
  • 太阳辐照度: {sun_irradiance:.2f} W/m²
  • Blender光源强度: {sun_intensity:.2f}
  • 太阳角直径: {sun_angular_dia:.4f}° (真实值: 0.53°)

【地球反射光】
  • 轨道高度: {orbit_altitude_km:.1f} km
  • 轨道半径: {earth_params['orbit_radius_m']/1000:.1f} km
  • 地球张角: {math.degrees(math.acos(1 - earth_params['solid_angle']/(2*math.pi))):.2f}°
  • 反射辐照度: {earth_params['intensity']:.4f} W/m²
  • Blender光源强度: {earth_params['blender_intensity']:.2f}
  • 光源距离: {earth_params['distance_m']:.1f} m

【曝光建议】
  • 最佳曝光补偿: {exposure:.2f} EV
  • 总辐照度: {sun_irradiance + earth_params['intensity']:.2f} W/m²

════════════════════════════════════════════════════════════════
"""
        return report


def create_adaptive_lighting_config(
    orbit_altitude_km: float = 400.0,
    sun_distance_au: float = 1.0,
    sun_angle_deg: float = 0.0,
    manual_override: Optional[Dict] = None
) -> Dict:
    """
    创建自适应光照配置

    Args:
        orbit_altitude_km: 轨道高度（公里）
        sun_distance_au: 太阳距离（AU）
        sun_angle_deg: 太阳角度（度）
        manual_override: 手动覆盖参数的字典

    Returns:
        完整的光照配置字典
    """
    physics = PhysicsLighting(sun_distance_au)

    # 计算物理参数
    sun_intensity = physics.calculate_sun_intensity_blender()
    earth_params = physics.calculate_earth_reflection(orbit_altitude_km, sun_angle_deg)
    sun_angle_rad = physics.get_sun_angle_blender()
    optimal_exposure = physics.calculate_optimal_exposure(orbit_altitude_km, sun_angle_deg)

    # 生成配置
    config = {
        # 太阳光照
        'LIGHT_ENERGY': sun_intensity,
        'SUN_ANGLE': sun_angle_rad,

        # 地球反射光
        'enable_earth_light': True,
        'earth_light_auto': True,
        'earth_light_energy': earth_params['blender_intensity'],
        'earth_light_distance': earth_params['distance_m'],
        'earth_light_size': min(earth_params['distance_m'] * 0.5, 100.0),  # 限制最大尺寸

        # 曝光
        'exposure': optimal_exposure,

        # 元数据（用于记录）
        '_physics_metadata': {
            'orbit_altitude_km': orbit_altitude_km,
            'sun_distance_au': sun_distance_au,
            'sun_irradiance_wm2': physics.calculate_solar_irradiance(),
            'earth_reflection_wm2': earth_params['intensity'],
            'calculation_method': 'physics_based_v2.0'
        }
    }

    # 应用手动覆盖
    if manual_override:
        config.update(manual_override)

    return config


if __name__ == '__main__':
    # 测试代码
    print("="*70)
    print("物理光照计算模块测试")
    print("="*70)

    # 测试典型LEO轨道（400km）
    physics = PhysicsLighting(sun_distance_au=1.0)
    print(physics.generate_lighting_report(orbit_altitude_km=400, sun_angle_deg=0))

    # 测试不同轨道高度
    print("\n不同轨道高度的参数对比:")
    print("-"*70)
    for altitude in [200, 400, 600, 1000, 35786]:  # 35786km为地球同步轨道
        earth = physics.calculate_earth_reflection(altitude)
        print(f"  {altitude:>6} km: 反射光强度 = {earth['blender_intensity']:>8.2f}, "
              f"张角 = {math.degrees(math.acos(1 - earth['solid_angle']/(2*math.pi))):>6.2f}°")

    # 生成自适应配置示例
    print("\n生成自适应配置示例 (400km LEO):")
    print("-"*70)
    config = create_adaptive_lighting_config(orbit_altitude_km=400)
    for key, value in config.items():
        if not key.startswith('_'):
            print(f"  {key}: {value}")
