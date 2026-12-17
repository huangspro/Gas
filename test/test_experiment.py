"""Light、Gas 和 GasAbsorptionCell 的测试。"""

import math

from domain.experiment_object import GasAbsorptionCell, Light, Gas
from utils.meta import LN10


def test_light():
    """测试 Light 类。"""
    light = Light(400, 600, 100, True)

    # 测试平坦光强初始化
    light.init_flat_intensity(2.0)
    assert light.get_intensity(400) == 2.0
    assert light.get_intensity(500) == 2.0
    assert light.get_intensity(600) == 2.0

    # 测试光强设置与更新
    light.set_intensity_by_wave_length(450, 3.0)
    assert light.get_intensity(450) == 3.0
    light.set_intensity_by_wave_length(450, 4.0)
    assert light.get_intensity(450) == 4.0

    # 测试线性插值
    assert light.get_intensity(475) == 3.0

    # 测试超出范围
    assert light.get_intensity(300) == 0.0
    assert light.get_intensity(700) == 0.0


def test_gas():
    """测试 Gas 类。"""
    gas = Gas("CO2", 0.5)

    # 测试吸光系数设置
    assert gas.set_epsilon(400, 1.0) is True
    assert gas.set_epsilon(500, 2.0) is True
    assert gas.set_epsilon(600, 4.0) is True

    # 测试精确查询
    assert gas.get_epsilon(400) == 1.0
    assert gas.get_epsilon(500) == 2.0

    # 测试线性插值
    assert gas.get_epsilon(450) == 1.5
    assert gas.get_epsilon(550) == 3.0

    # 测试更新
    gas.set_epsilon(500, 3.0)
    assert gas.get_epsilon(500) == 3.0

    # 测试波长列表有序
    assert gas.wavelengths == [400, 500, 600]

    # 测试超出范围
    assert gas.get_epsilon(300) == -1
    assert gas.get_epsilon(700) == -1


def test_cell():
    """测试 GasAbsorptionCell 类。"""
    # 创建平坦入射光
    light = Light(400, 600, 100, True)
    light.init_flat_intensity(10.0)

    # 创建两种气体
    gas1 = Gas("CO2", 0.5)
    gas1.set_epsilon(400, 0.1)
    gas1.set_epsilon(500, 0.1)
    gas1.set_epsilon(600, 0.1)

    gas2 = Gas("CH4", 0.2)
    gas2.set_epsilon(400, 0.2)
    gas2.set_epsilon(500, 0.2)
    gas2.set_epsilon(600, 0.2)

    # 创建吸收池
    cell = GasAbsorptionCell(light, [gas1, gas2], 2.0)

    # 执行计算
    cell.forward()

    # 理论总吸收：epsilon * 浓度 * 光程(cm)，光程 2 m 转 200 cm
    total_absorption = (0.1 * 0.5 + 0.2 * 0.2) * 2.0 * 100.0
    expected = 10.0 * math.exp(-LN10 * total_absorption)

    # 验证出射光强
    assert math.isclose(cell.light_out.get_intensity(400), expected, rel_tol=1e-9)
    assert math.isclose(cell.light_out.get_intensity(500), expected, rel_tol=1e-9)
    assert math.isclose(cell.light_out.get_intensity(600), expected, rel_tol=1e-9)


if __name__ == "__main__":
    test_light()
    test_gas()
    test_cell()
    print("所有测试通过！")
