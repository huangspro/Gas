import random

from domain.dataset import GasDataset
from domain.experiment_object import Gas, Light, GasAbsorptionCell
from domain.sensor import TCS3448


def create_random_gas_dataset(
    gas_names: list[str] | None = None,
    data_points: int = 100,
    min_wave_length: int = 400,
    step: float = 1.0,
    concentration_range: tuple[float, float] = (0.1, 1.0),
    epsilon_range: tuple[float, float] = (0.0, 1.0),
) -> GasDataset:
    """
    创建随机气体数据集。

    Args:
        gas_names: 气体名称列表，默认包含 CO2、H2O、CH4。
        data_points: 每种气体的吸收系数数据点数量。
        min_wave_length: 起始波长。
        step: 波长间隔。
        concentration_range: 气体浓度随机范围。
        epsilon_range: 摩尔吸光系数随机范围。

    Returns:
        GasDataset: 初始化完成的气体数据集。
    """
    if data_points <= 0:
        raise ValueError("data_points 必须大于 0")

    if step <= 0:
        raise ValueError("step 必须大于 0")

    if concentration_range[0] > concentration_range[1]:
        raise ValueError("浓度范围不合法")

    if epsilon_range[0] > epsilon_range[1]:
        raise ValueError("吸收系数范围不合法")

    if gas_names is None:
        gas_names = ["CO2", "H2O", "CH4"]

    dataset = GasDataset()

    for gas_name in gas_names:
        # 随机生成气体浓度
        concentration = random.uniform(*concentration_range)

        gas = Gas(
            name=gas_name,
            concentration=concentration,
        )

        # 生成指定数量的波长及其吸收系数
        for index in range(data_points):
            wave_length = min_wave_length + index * step

            epsilon = random.uniform(*epsilon_range)

            gas.set_epsilon(
                wave_length=wave_length,
                epsilon=epsilon,
            )

        dataset.data[gas_name] = gas

    return dataset


def create_random_light(
    min_wave_length: int = 400,
    max_wave_length: int = 800,
    step: float = 1.0,
    intensity_range: tuple[float, float] = (0.5, 1.0),
) -> Light:
    """
    创建随机光源。

    Args:
        min_wave_length: 最小波长。
        max_wave_length: 最大波长。
        step: 波长间隔。
        intensity_range: 光强随机范围。

    Returns:
        Light: 初始化完成的光源对象。
    """
    light = Light(
        min_wave_length=min_wave_length,
        max_wave_length=max_wave_length,
        step=step,
    )

    count = int((max_wave_length - min_wave_length) / step)

    for index in range(count + 1):
        wave_length = min_wave_length + index * step
        intensity = random.uniform(*intensity_range)

        light.set_intensity_by_wave_length(
            wave_length,
            intensity,
        )

    return light


def create_random_gas_absorption_cell(
    gas_list: list[Gas],
    min_wave_length: int = 400,
    max_wave_length: int = 800,
    step: float = 1.0,
    light_path_distance: float = 10.0,
    intensity_range: tuple[float, float] = (0.5, 1.0),
) -> GasAbsorptionCell:
    """
    创建随机入射光的气体吸收池。

    Args:
        gas_list: 参与吸收的气体列表。
        min_wave_length: 最小波长。
        max_wave_length: 最大波长。
        step: 波长间隔。
        light_path_distance: 光传播距离。
        intensity_range: 入射光强随机范围。

    Returns:
        GasAbsorptionCell: 气体吸收池对象。
    """
    light = create_random_light(
        min_wave_length=min_wave_length,
        max_wave_length=max_wave_length,
        step=step,
        intensity_range=intensity_range,
    )

    return GasAbsorptionCell(
        light_in=light,
        gas_list=gas_list,
        light_path_distance=light_path_distance,
    )



def create_random_tcs3448(
    min_wave_length: int = 390,
    max_wave_length: int = 870,
    step: float = 1.0,
    response_range: tuple[float, float] = (0.0, 1.0),
) -> TCS3448:
    """
    创建具有随机光谱响应函数的 TCS3448 传感器。

    Args:
        min_wave_length: 最小响应波长。
        max_wave_length: 最大响应波长。
        step: 波长间隔。
        response_range: 响应系数随机范围。

    Returns:
        TCS3448: 初始化完成的传感器对象。
    """
    if step <= 0:
        raise ValueError("step 必须大于 0")

    if min_wave_length > max_wave_length:
        raise ValueError("波长范围不合法")

    if response_range[0] > response_range[1]:
        raise ValueError("响应系数范围不合法")

    sensor = TCS3448()

    # 加载 TCS3448 固定的通道配置
    sensor.load_sensor_setting()

    # 随机生成各波长对应的光谱响应系数
    count = int((max_wave_length - min_wave_length) / step)

    for index in range(count + 1):
        wave_length = min_wave_length + index * step

        sensor.response_function[wave_length] = random.uniform(
            *response_range
        )

    return sensor
