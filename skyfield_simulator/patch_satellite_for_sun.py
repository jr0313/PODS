"""
自动修改 satellite.py 以支持太阳角度文件

功能:
1. 在 read_stk_euler() 后添加 read_sun_angles() 方法
2. 在 merge_pos_att() 后添加 merge_sun_angles() 方法
3. 修改 load_stk_data() 读取太阳角度
4. 修改 update_camera() 使用真实太阳角度

使用方法:
    python patch_satellite_for_sun.py
"""

from pathlib import Path
import re

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
SATELLITE_PY = PROJECT_ROOT / "satellite.py"
BACKUP_FILE = PROJECT_ROOT / "satellite_backup.py"

def backup_file():
    """备份原文件"""
    if not BACKUP_FILE.exists():
        import shutil
        shutil.copy(SATELLITE_PY, BACKUP_FILE)
        print(f"✅ 已备份原文件: {BACKUP_FILE}")
    else:
        print(f"⚠️ 备份文件已存在，跳过备份")

def read_file():
    """读取文件内容"""
    with open(SATELLITE_PY, 'r', encoding='utf-8') as f:
        return f.read()

def write_file(content):
    """写入文件"""
    with open(SATELLITE_PY, 'w', encoding='utf-8') as f:
        f.write(content)

def add_read_sun_angles_method(content):
    """添加 read_sun_angles() 方法"""
    # 查找 read_stk_euler 方法的结束位置
    pattern = r'(def read_stk_euler\(self, csv_path\):.*?return df\[\[.*?\]\])'

    method_code = '''

    def read_sun_angles(self, csv_path):
        """读取太阳角度数据（自动添加）"""
        df = self._load_and_validate_csv(csv_path, "太阳角度数据")
        df.columns = [c.split()[0] for c in df.columns]
        df['Time'] = pd.to_datetime(df['Time'], format='mixed', dayfirst=False, errors='coerce')
        print(f"✅ 太阳角度数据加载成功: {len(df)} 行")
        return df[['Time', 'Elevation', 'Azimuth']]'''

    # 检查是否已存在
    if 'def read_sun_angles' in content:
        print("⚠️ read_sun_angles() 方法已存在，跳过")
        return content

    # 在 read_stk_euler 后添加
    content = re.sub(pattern, r'\1' + method_code, content, flags=re.DOTALL)
    print("✅ 已添加 read_sun_angles() 方法")
    return content

def add_merge_sun_angles_method(content):
    """添加 merge_sun_angles() 方法"""
    # 查找 merge_pos_att 方法的结束位置
    pattern = r'(def merge_pos_att\(self, pos_df, att_df\):.*?return merged)'

    method_code = '''

    def merge_sun_angles(self, pos_att_df, sun_df):
        """将太阳角度数据合并到位置姿态数据中（自动添加）"""
        if sun_df is None:
            return pos_att_df

        pos_att_df = pos_att_df.sort_values("Time")
        sun_df = sun_df.sort_values("Time")

        merged = pd.merge_asof(
            pos_att_df, sun_df, on="Time",
            direction="nearest",
            tolerance=pd.Timedelta("1s")
        )

        merged = merged.dropna().reset_index(drop=True)
        print(f"合并太阳角度: 位置帧数={len(pos_att_df)}, 太阳帧数={len(sun_df)}, 合并后={len(merged)}")
        return merged'''

    # 检查是否已存在
    if 'def merge_sun_angles' in content:
        print("⚠️ merge_sun_angles() 方法已存在，跳过")
        return content

    # 在 merge_pos_att 后添加
    content = re.sub(pattern, r'\1' + method_code, content, flags=re.DOTALL)
    print("✅ 已添加 merge_sun_angles() 方法")
    return content

def modify_load_stk_data(content):
    """修改 load_stk_data() 方法"""
    # 查找 load_stk_data 方法中创建地球反射光之前的位置
    pattern = r'(print\(f"CloudSat数据帧数: \{len\(self\.tgt_data\)\}"\))\s+(# ====== 创建地球反射光)'

    sun_code = '''

        # ========== 读取太阳角度数据（可选，自动添加）==========
        sun_angles_path = STK_PATHS.get("SUN_ANGLES")

        if sun_angles_path and Path(sun_angles_path).exists():
            # 读取太阳角度文件
            sun_data = self.read_sun_angles(sun_angles_path)
            # 合并到 obs_data 中
            self.obs_data = self.merge_sun_angles(self.obs_data, sun_data)
            print(f"☀️ 太阳角度数据帧数: {len(sun_data)}")
            print(f"   俯仰角范围: {sun_data['Elevation'].min():.1f}° ~ {sun_data['Elevation'].max():.1f}°")
            print(f"   方位角范围: {sun_data['Azimuth'].min():.1f}° ~ {sun_data['Azimuth'].max():.1f}°")
            self.use_real_sun = True
        else:
            # 没有太阳角度文件，使用配置文件中的固定角度
            self.use_real_sun = False
            print(f"☀️ 使用固定太阳角度: 俯仰={self.config['RAD_FU']}°, 方位={self.config['RAD_CE']}°")

        '''

    # 检查是否已修改
    if 'self.use_real_sun' in content:
        print("⚠️ load_stk_data() 已包含太阳角度读取代码，跳过")
        return content

    # 在创建地球反射光之前添加
    content = re.sub(pattern, r'\1' + sun_code + r'\2', content)
    print("✅ 已修改 load_stk_data() 方法")
    return content

def modify_update_camera(content):
    """修改 update_camera() 方法"""
    # 查找太阳光照设置部分
    pattern = r'(# === 光源方向缓存优化 ===.*?)(current_light_angles = \(self\.config\["RAD_FU"\], self\.config\["RAD_CE"\]\).*?# 如果角度未变化，跳过日志输出（减少控制台输出）)'

    new_code = r'''\1# === 太阳光照方向（自动添加）===
        if hasattr(self, 'use_real_sun') and self.use_real_sun and 'Elevation' in obs_row and 'Azimuth' in obs_row:
            # 使用真实太阳角度（从 Sun-Angles.csv）
            elevation = obs_row['Elevation']
            azimuth = obs_row['Azimuth']

            # 设置光照方向
            self.light.rotation_euler = Euler((radians(elevation), radians(azimuth), 0), 'XYZ')

            print(f"☀️ 真实太阳角度: 俯仰={elevation:.1f}°, 方位={azimuth:.1f}°, 能量={self.light_energy:.1f}")
        else:
            # 使用固定太阳角度（从配置文件）
            \2'''

    # 检查是否已修改
    if 'use_real_sun' in content and 'update_camera' in content:
        print("⚠️ update_camera() 已包含真实太阳角度代码，跳过")
        return content

    # 替换
    content = re.sub(pattern, new_code, content, flags=re.DOTALL)
    print("✅ 已修改 update_camera() 方法")
    return content

def main():
    """主函数"""
    print("\n" + "="*60)
    print("🔧 自动修改 satellite.py 以支持太阳角度文件")
    print("="*60)

    if not SATELLITE_PY.exists():
        print(f"❌ 错误: 找不到 satellite.py")
        print(f"   路径: {SATELLITE_PY}")
        return

    print(f"✅ 找到 satellite.py: {SATELLITE_PY}")

    # 备份
    print("\n📋 备份原文件...")
    backup_file()

    # 读取文件
    print("\n📖 读取文件...")
    content = read_file()
    print(f"✅ 文件大小: {len(content)} 字符")

    # 应用修改
    print("\n🔧 应用修改...")
    content = add_read_sun_angles_method(content)
    content = add_merge_sun_angles_method(content)
    content = modify_load_stk_data(content)
    content = modify_update_camera(content)

    # 写入文件
    print("\n💾 保存修改...")
    write_file(content)
    print(f"✅ 已保存: {SATELLITE_PY}")

    # 完成
    print("\n" + "="*60)
    print("✅ 修改完成！")
    print("="*60)
    print(f"\n💡 下一步:")
    print(f"   1. 检查修改是否正确")
    print(f"   2. 在 STK_PATHS 中添加 'SUN_ANGLES' 路径（可选）")
    print(f"   3. 运行 satellite.py 测试")
    print(f"\n📝 如需恢复原文件:")
    print(f"   cp {BACKUP_FILE} {SATELLITE_PY}")

if __name__ == "__main__":
    main()
