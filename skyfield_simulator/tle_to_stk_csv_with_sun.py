"""
TLE 轨道数据导出为 STK CSV 格式（带真实太阳位置）

功能:
1. 从 TLE.txt 读取卫星数据
2. 使用 Skyfield 计算轨道
3. 使用 BSP 星历计算真实太阳位置
4. 导出为 STK CSV 格式（包含太阳角度）
5. 供 satellite.py 使用

使用方法:
    python tle_to_stk_csv_with_sun.py
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from skyfield.api import load, EarthSatellite
from pathlib import Path
from math import degrees, atan2, asin

# ===================================================================
# 配置
# ===================================================================
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent

# TLE 文件路径
TLE_FILE_PATH = PROJECT_ROOT / "data" / "1.MSX_TLE.txt"

# BSP 星历文件路径（可以使用 de421, de441, de442 等）
EPHEMERIS_PATH = PROJECT_ROOT / "data" / "de442.bsp"

# 输出目录
OUTPUT_DIR = PROJECT_ROOT / "stk_data_from_tle_with_sun"

# 仿真参数
SIMULATION_START_TIME = "2025-03-29 04:00:00"  # UTC（匹配你的起始时间）
SIMULATION_TIME_STEP = 6  # 秒（匹配你的时间间隔：6秒）
SIMULATION_NUM_FRAMES = 1000  # 总帧数（根据需要调整）

# ===================================================================
# TLE 读取
# ===================================================================
def load_tle_from_file(file_path):
    """从 TLE.txt 读取所有卫星"""
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"❌ TLE 文件不存在: {file_path}")

    satellites = {}

    with open(file_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    for i in range(0, len(lines), 3):
        if i + 2 >= len(lines):
            break

        name_line = lines[i]
        if '.' in name_line and name_line.split('.')[0].isdigit():
            sat_name = name_line.split('.', 1)[1].strip()
        else:
            sat_name = name_line.strip()

        line1 = lines[i + 1]
        line2 = lines[i + 2]

        if not (line1.startswith('1 ') and line2.startswith('2 ')):
            print(f"⚠️ 警告: 跳过无效的 TLE 数据（卫星: {sat_name}）")
            continue

        satellites[sat_name] = {
            "name": sat_name,
            "line1": line1,
            "line2": line2
        }
        print(f"✅ 读取 TLE: {sat_name}")

    return satellites

# ===================================================================
# LVLH 姿态计算
# ===================================================================
def calculate_lvlh_euler_angles(position_km, velocity_km_s):
    """
    计算 LVLH 姿态的欧拉角（度）
    返回: (A, B, C) 对应 STK 的 (Yaw, Pitch, Roll)
    """
    pos = position_km / np.linalg.norm(position_km)
    vel = velocity_km_s / np.linalg.norm(velocity_km_s)

    nadir = -pos
    orbit_normal = np.cross(pos, vel)
    orbit_normal = orbit_normal / np.linalg.norm(orbit_normal)
    velocity_dir = np.cross(orbit_normal, nadir)
    velocity_dir = velocity_dir / np.linalg.norm(velocity_dir)

    R = np.column_stack([velocity_dir, orbit_normal, nadir])

    sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)

    if sy > 1e-6:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0

    A = degrees(yaw)
    B = degrees(pitch)
    C = degrees(roll)

    return A, B, C

# ===================================================================
# 太阳位置计算
# ===================================================================
def calculate_sun_angles(earth_pos_km, sun_pos_km):
    """
    计算太阳相对于地球的方向角度

    参数:
        earth_pos_km: 地球位置（GCRS）
        sun_pos_km: 太阳位置（GCRS）

    返回:
        (elevation, azimuth) 俯仰角和方位角（度）
    """
    # 太阳相对于地球的方向向量
    sun_dir = sun_pos_km - earth_pos_km
    sun_dir = sun_dir / np.linalg.norm(sun_dir)

    # 转换为球坐标
    # 俯仰角（elevation）: 从 XY 平面向上的角度
    elevation = degrees(asin(sun_dir[2]))

    # 方位角（azimuth）: 在 XY 平面上从 X 轴逆时针的角度
    azimuth = degrees(atan2(sun_dir[1], sun_dir[0]))

    return elevation, azimuth

# ===================================================================
# 导出为 STK CSV 格式
# ===================================================================
def export_to_stk_csv(satellite_name, times, positions, velocities, attitudes, output_dir):
    """导出为 STK CSV 格式"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 导出位置和速度
    pos_file = output_dir / f"{satellite_name}-J2000 Position Velocity.csv"

    pos_data = {
        'Time (UTCG)': times,
        'x (km)': positions[:, 0],
        'y (km)': positions[:, 1],
        'z (km)': positions[:, 2],
        'vx (km/sec)': velocities[:, 0],
        'vy (km/sec)': velocities[:, 1],
        'vz (km/sec)': velocities[:, 2]
    }

    pos_df = pd.DataFrame(pos_data)

    with open(pos_file, 'w', encoding='utf-8') as f:
        f.write("# STK Position and Velocity Data (Generated from TLE)\n")
        pos_df.to_csv(f, index=False)

    print(f"✅ 导出位置数据: {pos_file}")

    # 2. 导出姿态
    att_file = output_dir / f"{satellite_name}-Euler Angles.csv"

    att_data = {
        'Time (UTCG)': times,
        'A (deg)': attitudes[:, 0],
        'B (deg)': attitudes[:, 1],
        'C (deg)': attitudes[:, 2]
    }

    att_df = pd.DataFrame(att_data)

    with open(att_file, 'w', encoding='utf-8') as f:
        f.write("# STK Euler Angles Data (Generated from TLE using LVLH)\n")
        att_df.to_csv(f, index=False)

    print(f"✅ 导出姿态数据: {att_file}")

# ===================================================================
# 导出太阳角度数据
# ===================================================================
def export_sun_angles(times, sun_elevations, sun_azimuths, output_dir):
    """导出太阳角度数据"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sun_file = output_dir / "Sun-Angles.csv"

    sun_data = {
        'Time (UTCG)': times,
        'Elevation (deg)': sun_elevations,
        'Azimuth (deg)': sun_azimuths
    }

    sun_df = pd.DataFrame(sun_data)

    with open(sun_file, 'w', encoding='utf-8') as f:
        f.write("# Sun Position Data (Calculated from JPL Ephemeris)\n")
        f.write("# Elevation: angle from XY plane (up/down)\n")
        f.write("# Azimuth: angle in XY plane from X axis (counterclockwise)\n")
        sun_df.to_csv(f, index=False)

    print(f"✅ 导出太阳角度: {sun_file}")

# ===================================================================
# 主函数
# ===================================================================
def main():
    """主函数"""
    print("\n" + "="*60)
    print("🛰️ TLE 轨道数据导出为 STK CSV 格式（带真实太阳位置）")
    print("="*60)

    # 1. 检查 BSP 文件
    if not EPHEMERIS_PATH.exists():
        print(f"\n❌ 错误: 找不到 BSP 星历文件")
        print(f"   路径: {EPHEMERIS_PATH}")
        print(f"\n💡 请先下载 de421.bsp:")
        print(f"   1. 访问: https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de421.bsp")
        print(f"   2. 保存到: {EPHEMERIS_PATH}")
        print(f"\n   或者使用不需要 BSP 的版本: tle_to_stk_csv.py")
        return

    print(f"✅ 找到 BSP 星历文件: {EPHEMERIS_PATH}")

    # 2. 读取 TLE 数据
    print("\n📂 读取 TLE 文件...")
    satellites = load_tle_from_file(TLE_FILE_PATH)

    if not satellites:
        print("❌ 没有找到有效的卫星数据")
        return

    print(f"\n✅ 找到 {len(satellites)} 个卫星")

    # 3. 初始化 Skyfield
    print("\n🌍 初始化 Skyfield...")
    ts = load.timescale()

    # 4. 加载星历
    print("🌞 加载 JPL 星历...")
    ephemeris = load(str(EPHEMERIS_PATH))
    earth = ephemeris['earth']
    sun = ephemeris['sun']
    print("✅ 星历加载成功")

    # 5. 生成时间序列
    print(f"\n⏱️ 生成时间序列...")
    start_time = datetime.strptime(SIMULATION_START_TIME, "%Y-%m-%d %H:%M:%S")

    time_series = []
    time_strings = []

    for i in range(SIMULATION_NUM_FRAMES):
        t = start_time + timedelta(seconds=i * SIMULATION_TIME_STEP)
        skyfield_time = ts.utc(t.year, t.month, t.day, t.hour, t.minute, t.second)
        time_series.append(skyfield_time)
        time_strings.append(t.strftime("%d %b %Y %H:%M:%S.%f")[:-3])

    print(f"✅ 时间序列: {SIMULATION_NUM_FRAMES} 帧")
    print(f"   起始: {start_time}")
    print(f"   步长: {SIMULATION_TIME_STEP} 秒")

    # 6. 计算太阳位置
    print("\n🌞 计算太阳位置...")
    sun_elevations = []
    sun_azimuths = []

    for i, t in enumerate(time_series):
        # 计算太阳相对于地球的位置
        sun_pos = earth.at(t).observe(sun).position.km
        earth_pos = np.array([0, 0, 0])  # 地球在 GCRS 原点

        elevation, azimuth = calculate_sun_angles(earth_pos, sun_pos)
        sun_elevations.append(elevation)
        sun_azimuths.append(azimuth)

        if (i + 1) % 200 == 0:
            print(f"   进度: {i+1}/{SIMULATION_NUM_FRAMES}")

    print(f"✅ 太阳位置计算完成")
    print(f"   俯仰角范围: {min(sun_elevations):.1f}° ~ {max(sun_elevations):.1f}°")
    print(f"   方位角范围: {min(sun_azimuths):.1f}° ~ {max(sun_azimuths):.1f}°")

    # 7. 导出太阳角度
    export_sun_angles(time_strings, sun_elevations, sun_azimuths, OUTPUT_DIR)

    # 8. 处理每个卫星
    for sat_name, tle_data in satellites.items():
        print("\n" + "="*60)
        print(f"🛰️ 处理卫星: {sat_name}")
        print("="*60)

        sat = EarthSatellite(
            tle_data["line1"],
            tle_data["line2"],
            tle_data["name"],
            ts
        )

        print("📊 计算轨道数据...")
        positions = []
        velocities = []
        attitudes = []

        for i, t in enumerate(time_series):
            geocentric = sat.at(t)
            pos_km = geocentric.position.km
            vel_km_s = geocentric.velocity.km_per_s

            A, B, C = calculate_lvlh_euler_angles(pos_km, vel_km_s)

            positions.append(pos_km)
            velocities.append(vel_km_s)
            attitudes.append([A, B, C])

            if (i + 1) % 200 == 0:
                print(f"   进度: {i+1}/{SIMULATION_NUM_FRAMES}")

        positions = np.array(positions)
        velocities = np.array(velocities)
        attitudes = np.array(attitudes)

        print(f"✅ 计算完成: {len(positions)} 帧")

        print("💾 导出 CSV 文件...")
        export_to_stk_csv(
            sat_name,
            time_strings,
            positions,
            velocities,
            attitudes,
            OUTPUT_DIR
        )

    # 9. 生成配置文件
    print("\n" + "="*60)
    print("📝 生成配置文件...")
    print("="*60)

    config_file = OUTPUT_DIR / "README.txt"
    sat_names = list(satellites.keys())

    with open(config_file, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("STK CSV 数据（从 TLE 生成，包含真实太阳位置）\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"TLE 文件: {TLE_FILE_PATH}\n")
        f.write(f"星历文件: {EPHEMERIS_PATH}\n")
        f.write(f"起始时间: {SIMULATION_START_TIME}\n")
        f.write(f"时间步长: {SIMULATION_TIME_STEP} 秒\n")
        f.write(f"总帧数: {SIMULATION_NUM_FRAMES}\n\n")
        f.write("卫星列表:\n")
        for i, name in enumerate(sat_names, 1):
            f.write(f"  {i}. {name}\n")
        f.write("\n太阳位置:\n")
        f.write(f"  文件: Sun-Angles.csv\n")
        f.write(f"  俯仰角: {min(sun_elevations):.1f}° ~ {max(sun_elevations):.1f}°\n")
        f.write(f"  方位角: {min(sun_azimuths):.1f}° ~ {max(sun_azimuths):.1f}°\n")
        f.write("\n")
        f.write("=" * 60 + "\n")
        f.write("如何在 satellite.py 中使用\n")
        f.write("=" * 60 + "\n\n")
        f.write("1. 修改 satellite.py 中的 STK_PATHS:\n\n")

        if len(sat_names) >= 2:
            f.write("STK_PATHS = {\n")
            f.write(f'    "OBS_POS": r"{OUTPUT_DIR}\\{sat_names[0]}-J2000 Position Velocity.csv",\n')
            f.write(f'    "OBS_ATT": r"{OUTPUT_DIR}\\{sat_names[0]}-Euler Angles.csv",\n')
            f.write(f'    "TGT_POS": r"{OUTPUT_DIR}\\{sat_names[1]}-J2000 Position Velocity.csv",\n')
            f.write(f'    "TGT_ATT": r"{OUTPUT_DIR}\\{sat_names[1]}-Euler Angles.csv",\n')
            f.write("}\n\n")

        f.write("2. 太阳角度数据:\n\n")
        f.write(f"   文件: {OUTPUT_DIR}\\Sun-Angles.csv\n")
        f.write("   包含每帧的真实太阳俯仰角和方位角\n")
        f.write("   可以在 satellite.py 中读取并应用到光源\n\n")

        f.write("3. 运行 satellite.py:\n\n")
        f.write("blender --python satellite.py\n\n")
        f.write("=" * 60 + "\n")

    print(f"✅ 配置文件: {config_file}")

    # 10. 完成
    print("\n" + "="*60)
    print("✅ 导出完成！")
    print("="*60)
    print(f"\n📂 输出目录: {OUTPUT_DIR}")
    print(f"📄 文件列表:")
    for file in sorted(OUTPUT_DIR.glob("*.csv")):
        print(f"   - {file.name}")
    print(f"\n💡 下一步:")
    print(f"   1. 查看 {config_file}")
    print(f"   2. 修改 satellite.py 中的 STK_PATHS")
    print(f"   3. （可选）读取 Sun-Angles.csv 应用真实太阳角度")
    print(f"   4. 运行 satellite.py")

if __name__ == "__main__":
    main()
