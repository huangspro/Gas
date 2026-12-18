"""根据传感器通道输出进行光谱重建。"""

import math

import numpy as np

from domain.experiment_object import Light
from domain.sensor import Sensor
from utils.math import least_squares


def get_response_matrix(
    sensor: Sensor, min: float, max: float, step: float
) -> list[list[float]]:
    """构造传感器各通道在波长网格上的响应矩阵。

    Args:
        sensor: 传感器对象。
        min: 最小波长（nm）。
        max: 最大波长（nm）。
        step: 波长采样间隔（nm）。

    Returns:
        每行对应一个通道、每列对应一个波长的响应矩阵。

    Example:
        matrix = get_response_matrix(TCS3448(), 400, 800, 1)
    """
    if step <= 0:
        raise ValueError("step 必须大于 0")

    if max < min:
        raise ValueError("max 必须大于或等于 min")

    # 计算采样点数量，加 1e-9 避免浮点误差导致少取一个点
    count: int = math.floor((max - min) / step + 1e-9)
    wavelengths: list[float] = [min + i * step for i in range(count + 1)]

    response_matrix: list[list[float]] = []

    # 每个通道的响应函数生成响应矩阵中的一行
    for response_function in sensor.response_function.values():
        response_wavelengths: np.ndarray = np.array(
            list(response_function.keys()), dtype=float
        )
        response_values: np.ndarray = np.array(
            list(response_function.values()), dtype=float
        )

        # 对响应函数插值，范围外取 0，并乘以步长完成离散积分
        row: list[float] = [
            float(
                np.interp(
                    wavelength,
                    response_wavelengths,
                    response_values,
                    left=0.0,
                    right=0.0,
                )
            )
            * step
            for wavelength in wavelengths
        ]

        response_matrix.append(row)

    return response_matrix


def calculate_real_light(
    sensor: Sensor,
    sensor_output: dict[str, float],
    min: int,
    max: int,
    step: float,
    lower_bound: float = 0,
    upper_bound: float = 1000000,
) -> Light:
    """
    根据传感器输出，通过最小二乘法反演真实光谱分布。

    Args:
        sensor: 传感器对象。
        sensor_output: 传感器各通道的输出。
        min: 最小波长。
        max: 最大波长。
        step: 波长采样间隔。
        lower_bound: 光强下界。
        upper_bound: 光强上界。

    Returns:
        Light: 反演得到的真实光谱。
    """

    # 获取传感器响应矩阵
    response_matrix: list[list[float]] = get_response_matrix(sensor, min, max, step)

    A: np.ndarray = np.array(response_matrix, dtype=float)

    # 获取通道名称，保证矩阵行与输出数据顺序一致
    channels: list[str] = list(sensor.response_function.keys())

    # 检查通道输出
    for channel in channels:
        if channel not in sensor_output:
            raise ValueError(f"缺少通道输出: {channel}")

    # 获取传感器增益并检查合法性
    gain: float = sensor.gain

    if gain <= 0:
        raise ValueError("传感器增益必须大于 0")

    # 消除增益和积分时间的影响
    b: np.ndarray = np.array(
        [
            sensor_output[channel]
            / (gain * sensor.channel_integral_times.get(channel, 0.01))
            for channel in channels
        ],
        dtype=float,
    )

    # 使用自定义最小二乘函数求解
    real_intensities: np.ndarray = least_squares(A, b, lower_bound, upper_bound)

    # 创建 Light 对象
    real_light: Light = Light(
        min_wave_length=int(min), max_wave_length=int(max), step=step
    )

    # 将反演结果写入 Light
    for index, intensity in enumerate(real_intensities):
        wavelength: float = min + index * step

        real_light.set_intensity_by_wave_length(wavelength, float(intensity))

    return real_light
