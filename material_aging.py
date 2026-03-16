"""
航天器材料老化模拟系统（Material Aging / Degradation）

模拟航天器在轨运行期间的真实材料老化效应：
1. 太阳能帆板的紫外线降解（变黄、变暗、反射率降低）
2. 多层绝缘材料（MLI）的原子氧侵蚀（褪色、撕裂）
3. 涂层氧化和变色（白色变黄）
4. 微陨石撞击造成的表面粗糙化
5. 辐射损伤导致的材料特性变化

物理基础：
- 紫外线辐射剂量累积：~1400 ESH/year (Equivalent Sun Hours)
- 原子氧通量：LEO轨道约10^15 atoms/cm²/s
- 微陨石撞击率：依赖轨道高度和面积
- 热循环次数：每轨道周期1次（约90-120分钟/周期）

应用：提升视觉导航系统对不同使用年限卫星的识别鲁棒性
"""

import bpy
import random
import math


class MaterialAgingSimulator:
    """航天器材料老化模拟器"""

    def __init__(self, config):
        """
        参数:
            config: 配置字典，包含老化相关参数
        """
        self.config = config
        self.enabled = config.get("enable_material_aging", False)

        # 老化程度配置
        self.aging_mode = config.get("aging_mode", "days")  # "days" 或 "ratio"
        self.aging_days = config.get("aging_days", 0)  # 在轨天数（0-3650天，约10年）
        self.aging_ratio = config.get("aging_ratio", 0.0)  # 老化比例（0.0-1.0）
        self.aging_random = config.get("aging_random", False)  # 是否随机老化
        self.aging_random_min = config.get("aging_random_min", 0)
        self.aging_random_max = config.get("aging_random_max", 365)

        # 不同材料的老化速率系数
        self.aging_rates = {
            "solar_panel": config.get("aging_rate_solar_panel", 2.0),  # 帆板最快
            "mli": config.get("aging_rate_mli", 1.5),  # 多层绝缘材料
            "coating": config.get("aging_rate_coating", 1.2),  # 白色涂层
            "metal": config.get("aging_rate_metal", 0.5),  # 金属表面最慢
            "default": config.get("aging_rate_default", 1.0),
        }

        # Clone Material 方案的材质跟踪
        # 结构: {object_name: {mat_slot_index: (original_mat, cloned_mat)}}
        self._cloned_materials = {}

        print(f"\n{'='*60}")
        print("材料老化系统初始化")
        print(f"{'='*60}")
        if self.enabled:
            print(f"  状态: 已启用")
            print(f"  模式: {self.aging_mode}")
            if self.aging_mode == "days":
                print(f"  在轨天数: {self.aging_days} 天")
            else:
                print(f"  老化比例: {self.aging_ratio:.2%}")
            print(f"  随机模式: {'是' if self.aging_random else '否'}")
            print(f"  材质模式: Clone Material（安全模式）")
        else:
            print(f"  状态: 已禁用")

    def get_aging_factor(self, material_type="default"):
        """
        计算材料的实际老化因子

        参数:
            material_type: 材料类型（"solar_panel", "mli", "coating", "metal"）

        返回:
            aging_factor: 0.0-1.0，0表示全新，1表示完全老化
        """
        if not self.enabled:
            return 0.0

        # 如果启用随机模式，每帧生成新的老化程度
        if self.aging_random:
            days = random.uniform(self.aging_random_min, self.aging_random_max)
            base_factor = self._days_to_ratio(days)
        elif self.aging_mode == "days":
            base_factor = self._days_to_ratio(self.aging_days)
        else:
            base_factor = self.aging_ratio

        # 应用材料特定的老化速率
        rate = self.aging_rates.get(material_type, self.aging_rates["default"])
        aging_factor = base_factor * rate

        # 限制在0-1之间
        return min(1.0, max(0.0, aging_factor))

    def _days_to_ratio(self, days):
        """
        将在轨天数转换为老化比例（非线性关系）

        真实老化是指数衰减：degradation = 1 - exp(-k*t)
        这里使用简化的对数曲线
        """
        if days <= 0:
            return 0.0

        # 使用对数曲线：前期老化快，后期趋于饱和
        # 假设3650天（10年）达到90%老化
        max_days = 3650.0
        k = 2.3 / max_days  # k = -ln(1-0.9) / max_days ≈ 0.00063

        ratio = 1.0 - math.exp(-k * days)
        return ratio

    def apply_aging_to_object(self, obj, material_type=None):
        """
        对单个物体应用材料老化效果

        参数:
            obj: Blender物体对象
            material_type: 材料类型（如果为None，则自动判断）
        """
        if not self.enabled or obj is None:
            return 0.0

        # 如果指定了材料类型，使用指定的；否则自动判断
        if material_type is None:
            # 判断材料类型（基于物体名称）
            obj_name_lower = obj.name.lower()
            if "panel" in obj_name_lower or "solar" in obj_name_lower:
                material_type = "solar_panel"
            elif "mli" in obj_name_lower or "insulation" in obj_name_lower:
                material_type = "mli"
            elif "body" in obj_name_lower or "bus" in obj_name_lower:
                material_type = "coating"
            elif "antenna" in obj_name_lower or "metal" in obj_name_lower:
                material_type = "metal"
            else:
                material_type = "default"

        aging_factor = self.get_aging_factor(material_type)

        # 遍历物体的所有材质
        if obj.data and hasattr(obj.data, 'materials'):
            for mat_slot in obj.material_slots:
                if mat_slot.material:
                    self._apply_aging_to_material(
                        mat_slot.material, aging_factor, material_type
                    )

        return aging_factor

    def _apply_aging_to_material(self, material, aging_factor, material_type):
        """
        修改材质节点以模拟老化效果

        参数:
            material: Blender材质对象
            aging_factor: 老化因子（0-1）
            material_type: 材料类型
        """
        if not material.use_nodes:
            return

        nodes = material.node_tree.nodes

        # 查找 Principled BSDF 节点
        bsdf = None
        for node in nodes:
            if node.type == 'BSDF_PRINCIPLED':
                bsdf = node
                break

        if bsdf is None:
            return

        # === 1. 颜色变化（变黄、变暗）===
        # 获取原始颜色
        original_color = list(bsdf.inputs['Base Color'].default_value)

        # 应用老化效果
        aged_color = self._age_color(original_color, aging_factor, material_type)
        bsdf.inputs['Base Color'].default_value = aged_color

        # === 2. 粗糙度增加（表面粗糙化）===
        original_roughness = bsdf.inputs['Roughness'].default_value
        # 粗糙度增加：0.0-0.3 → 0.3-0.9
        roughness_increase = aging_factor * 0.6
        aged_roughness = min(0.95, original_roughness + roughness_increase)
        bsdf.inputs['Roughness'].default_value = aged_roughness

        # === 3. 金属度降低（氧化）===
        if bsdf.inputs['Metallic'].default_value > 0.5:
            original_metallic = bsdf.inputs['Metallic'].default_value
            # 金属表面氧化，金属度降低
            metallic_decrease = aging_factor * 0.3
            aged_metallic = max(0.2, original_metallic - metallic_decrease)
            bsdf.inputs['Metallic'].default_value = aged_metallic

        # === 4. 镜面反射减弱 ===
        original_specular = bsdf.inputs['Specular'].default_value
        specular_decrease = aging_factor * 0.3
        aged_specular = max(0.2, original_specular - specular_decrease)
        bsdf.inputs['Specular'].default_value = aged_specular

    def _age_color(self, color, aging_factor, material_type):
        """
        模拟颜色随时间的变化

        参数:
            color: [R, G, B, A] 原始颜色
            aging_factor: 老化因子（0-1）
            material_type: 材料类型

        返回:
            aged_color: [R, G, B, A] 老化后的颜色
        """
        r, g, b, a = color

        if material_type == "solar_panel":
            # 太阳能帆板：蓝色硅片变暗，轻微变黄
            darkening = 1.0 - aging_factor * 0.4  # 最多暗40%
            yellowing = aging_factor * 0.15  # 轻微变黄
            r = min(1.0, r * darkening + yellowing)
            g = g * darkening
            b = b * darkening * 0.9  # 蓝色衰减更快

        elif material_type == "mli":
            # 多层绝缘材料（金色Kapton）：褪色变暗
            darkening = 1.0 - aging_factor * 0.5
            r = r * darkening
            g = g * darkening * 0.85  # 金色褪色
            b = b * darkening

        elif material_type == "coating":
            # 白色涂层：变黄变暗
            darkening = 1.0 - aging_factor * 0.35
            yellowing = aging_factor * 0.25  # 显著变黄
            r = min(1.0, r * darkening + yellowing)
            g = g * darkening + yellowing * 0.8
            b = b * darkening

        elif material_type == "metal":
            # 金属表面：轻微氧化变暗
            darkening = 1.0 - aging_factor * 0.2
            r = r * darkening
            g = g * darkening
            b = b * darkening

        else:
            # 默认：整体变暗
            darkening = 1.0 - aging_factor * 0.3
            r = r * darkening
            g = g * darkening
            b = b * darkening

        return [r, g, b, a]

    def apply_aging_to_scene(self, objects=None):
        """
        对整个场景或指定物体列表应用老化效果

        参数:
            objects: 物体列表，None表示处理所有物体
        """
        if not self.enabled:
            print("  材料老化: 已禁用")
            return

        if objects is None:
            objects = bpy.data.objects

        aging_stats = {}

        for obj in objects:
            if obj.type == 'MESH':
                aging_factor = self.apply_aging_to_object(obj)
                if aging_factor > 0:
                    aging_stats[obj.name] = aging_factor

        # 打印老化统计
        if aging_stats:
            print(f"\n材料老化应用成功:")
            for obj_name, factor in sorted(aging_stats.items(), key=lambda x: -x[1]):
                print(f"  {obj_name}: {factor:.2%} 老化")
        else:
            print("  材料老化: 无可应用的物体")

    def randomize_aging(self):
        """为当前帧生成随机老化参数（用于数据增强）"""
        if self.aging_random:
            days = random.uniform(self.aging_random_min, self.aging_random_max)
            self.aging_days = days
            print(f"  随机老化: {days:.0f} 天")

    # ========== Clone Material 方案的核心方法 ==========

    def clone_materials_for_objects(self, objects):
        """
        为指定物体的所有材质创建克隆版本

        参数:
            objects: 物体列表

        返回:
            克隆数量统计
        """
        if not self.enabled:
            return 0

        clone_count = 0
        self._cloned_materials = {}

        for obj in objects:
            if obj.type != 'MESH' or not hasattr(obj.data, 'materials'):
                continue

            obj_key = obj.name
            self._cloned_materials[obj_key] = {}

            for mat_slot_idx, mat_slot in enumerate(obj.material_slots):
                if not mat_slot.material:
                    continue

                original_mat = mat_slot.material

                # 创建克隆材质
                cloned_mat = original_mat.copy()
                cloned_mat.name = f"{original_mat.name}_aged_{id(cloned_mat)}"

                # 保存原始属性值
                original_props = self._save_material_properties(original_mat)

                # 记录映射关系（不保存mat_slot引用，只保存对象和索引）
                self._cloned_materials[obj_key][mat_slot_idx] = {
                    'original': original_mat,
                    'cloned': cloned_mat,
                    'object': obj,
                    'mat_slot_idx': mat_slot_idx,
                    'original_props': original_props  # 保存原始属性以便恢复
                }

                clone_count += 1

        if clone_count > 0:
            print(f"  ✓ 已创建 {clone_count} 个材质克隆")

        return clone_count

    def _save_material_properties(self, material):
        """保存材质的原始属性值"""
        if not material.use_nodes:
            return {}

        nodes = material.node_tree.nodes
        bsdf = None
        for node in nodes:
            if node.type == 'BSDF_PRINCIPLED':
                bsdf = node
                break

        if bsdf is None:
            return {}

        return {
            'base_color': list(bsdf.inputs['Base Color'].default_value),
            'roughness': bsdf.inputs['Roughness'].default_value,
            'metallic': bsdf.inputs['Metallic'].default_value,
            'specular': bsdf.inputs['Specular'].default_value,
        }

    def _restore_material_to_original(self, cloned_mat, original_props):
        """从保存的属性恢复克隆材质到原始状态"""
        if not cloned_mat.use_nodes or not original_props:
            return

        nodes = cloned_mat.node_tree.nodes
        bsdf = None
        for node in nodes:
            if node.type == 'BSDF_PRINCIPLED':
                bsdf = node
                break

        if bsdf is None:
            return

        bsdf.inputs['Base Color'].default_value = original_props['base_color']
        bsdf.inputs['Roughness'].default_value = original_props['roughness']
        bsdf.inputs['Metallic'].default_value = original_props['metallic']
        bsdf.inputs['Specular'].default_value = original_props['specular']

    def apply_aging_to_cloned_materials(self, objects):
        """
        对克隆的材质应用老化效果（不动原始材质）

        参数:
            objects: 物体列表
        """
        if not self.enabled or not self._cloned_materials:
            return

        for obj_key, mat_slots_info in self._cloned_materials.items():
            # 判断材料类型（基于对象名称）
            obj_name_lower = obj_key.lower()
            if "panel" in obj_name_lower or "solar" in obj_name_lower:
                material_type = "solar_panel"
            elif "mli" in obj_name_lower or "insulation" in obj_name_lower:
                material_type = "mli"
            elif "body" in obj_name_lower or "bus" in obj_name_lower:
                material_type = "coating"
            elif "antenna" in obj_name_lower or "metal" in obj_name_lower:
                material_type = "metal"
            else:
                material_type = "default"

            aging_factor = self.get_aging_factor(material_type)

            for mat_slot_idx, mat_info in mat_slots_info.items():
                try:
                    cloned_mat = mat_info['cloned']
                    original_props = mat_info['original_props']
                    obj = mat_info['object']
                    slot_idx = mat_info['mat_slot_idx']

                    # 关键：每次先恢复到原始状态，再应用老化
                    self._restore_material_to_original(cloned_mat, original_props)

                    # 应用老化到克隆材质
                    self._apply_aging_to_material(cloned_mat, aging_factor, material_type)

                    # 通过对象和索引动态访问材质槽
                    if slot_idx < len(obj.material_slots):
                        obj.material_slots[slot_idx].material = cloned_mat
                except Exception as e:
                    print(f"  ⚠️ 应用老化时出错 ({obj_key}): {e}")

    def restore_original_materials(self, objects):
        """
        恢复原始材质指向（但不删除克隆）

        参数:
            objects: 物体列表（可选，如果为None则恢复所有）
        """
        if not self._cloned_materials:
            return

        for obj_key, mat_slots_info in self._cloned_materials.items():
            for mat_slot_idx, mat_info in mat_slots_info.items():
                try:
                    original_mat = mat_info['original']
                    obj = mat_info['object']
                    slot_idx = mat_info['mat_slot_idx']

                    # 通过对象和索引动态访问材质槽，恢复原始
                    if slot_idx < len(obj.material_slots):
                        obj.material_slots[slot_idx].material = original_mat
                except Exception as e:
                    print(f"  ⚠️ 恢复材质时出错 ({obj_key}): {e}")

        # 注意：不清空 _cloned_materials，克隆材质保留供下一帧使用
        # 真正的清理在 cleanup() 中完成

    def apply_aging_with_cloning(self, objects):
        """
        完整的老化应用流程：克隆 → 老化 → 准备渲染
        （不调用此方法，应在渲染循环中分步调用）

        参数:
            objects: 物体列表
        """
        self.clone_materials_for_objects(objects)
        self.apply_aging_to_cloned_materials(objects)

    def cleanup(self):
        """
        最终清理资源：恢复原始材质、删除克隆、清空字典
        应在渲染完成后调用（在 try-finally 中）
        """
        if not self._cloned_materials:
            return

        # 第一步：恢复材质槽指向原始
        for obj_key, mat_slots_info in self._cloned_materials.items():
            for mat_slot_idx, mat_info in mat_slots_info.items():
                try:
                    original_mat = mat_info['original']
                    obj = mat_info['object']
                    slot_idx = mat_info['mat_slot_idx']

                    # 恢复指向原始材质
                    if slot_idx < len(obj.material_slots):
                        obj.material_slots[slot_idx].material = original_mat
                except Exception as e:
                    print(f"  ⚠️ 恢复材质时出错: {e}")

        # 第二步：删除所有克隆材质
        cleanup_count = 0
        for obj_key, mat_slots_info in self._cloned_materials.items():
            for mat_slot_idx, mat_info in mat_slots_info.items():
                try:
                    cloned_mat = mat_info['cloned']
                    if cloned_mat and cloned_mat.name in bpy.data.materials:
                        bpy.data.materials.remove(cloned_mat)
                        cleanup_count += 1
                except Exception as e:
                    print(f"  ⚠️ 删除克隆材质时出错: {e}")

        # 第三步：清空记录
        self._cloned_materials = {}

        if cleanup_count > 0:
            print(f"  ✓ 已删除 {cleanup_count} 个克隆材质")


def add_aging_noise_texture(material, aging_factor):
    """
    （高级）添加噪声纹理模拟不均匀老化和微陨石撞击

    参数:
        material: Blender材质
        aging_factor: 老化因子
    """
    if not material.use_nodes or aging_factor < 0.1:
        return

    nodes = material.node_tree.nodes
    links = material.node_tree.links

    # 查找BSDF节点
    bsdf = None
    for node in nodes:
        if node.type == 'BSDF_PRINCIPLED':
            bsdf = node
            break

    if bsdf is None:
        return

    # 创建噪声纹理（模拟不均匀老化）
    noise_tex = nodes.new('ShaderNodeTexNoise')
    noise_tex.location = (-400, 0)
    noise_tex.inputs['Scale'].default_value = 50.0  # 细节程度
    noise_tex.inputs['Detail'].default_value = 10.0
    noise_tex.inputs['Roughness'].default_value = 0.7

    # 创建ColorRamp控制噪声强度（调整噪声分布曲线）
    color_ramp = nodes.new('ShaderNodeValToRGB')
    color_ramp.location = (-200, 0)
    color_ramp.color_ramp.elements[0].position = 0.3
    color_ramp.color_ramp.elements[1].position = 0.7

    # 创建RGBToBW节点将RGB转换为标量（Blender 4.x+）
    # 这样可以使用ColorRamp的曲线控制，又能得到标量输出
    rgb_to_bw = nodes.new('ShaderNodeRGBToBW')
    rgb_to_bw.location = (-150, 0)

    # 创建Mix节点混合到粗糙度
    mix_node = nodes.new('ShaderNodeMix')
    mix_node.location = (-50, 0)
    mix_node.data_type = 'FLOAT'  # FLOAT类型，因为粗糙度是标量
    mix_node.inputs['Factor'].default_value = aging_factor * 0.5

    # 连接节点 - ✅ 修复：保持类型一致
    # 噪声标量(Fac) → ColorRamp标量输入
    links.new(noise_tex.outputs['Fac'], color_ramp.inputs['Fac'])
    # ColorRamp的RGB输出 → RGBToBW转换为标量
    links.new(color_ramp.outputs['Color'], rgb_to_bw.inputs['Color'])
    # 转换后的标量 → Mix节点的B输入（FLOAT匹配）
    links.new(rgb_to_bw.outputs['Val'], mix_node.inputs['B'])
    # Mix输出标量 → 粗糙度输入
    links.new(mix_node.outputs['Result'], bsdf.inputs['Roughness'])

    print(f"  添加了噪声纹理到材质: {material.name}")
