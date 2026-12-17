"""光谱重建工具的测试。"""

from pathlib import Path

import numpy as np

from domain.experiment_object import Light
from domain.sensor import TCS3448
from utils.spectral_recontruction import (
    calculate_real_light,
    get_response_matrix,
)
from utils.visualize import plot_multiple


VISUALIZE_DIR = Path(__file__).resolve().parents[1] / "data" / "visualize"


class SimpleSensor:
    """用于精确重建测试的简单传感器。"""

    def __init__(self) -> None:
        """初始化两个相互独立的响应通道。"""
        self.gain = 1
        self.channel_integral_times = {"A": 1.0, "B": 1.0}
        self.response_function = {
            "A": {400: 1.0, 401: 0.0},
            "B": {400: 0.0, 401: 1.0},
        }


def test_get_response_matrix_basic():
    """测试响应矩阵的维度和数值范围。

    Example:
        test_get_response_matrix_basic()
    """
    sensor = TCS3448()
    matrix = get_response_matrix(sensor, 380, 1000, 1)

    assert len(matrix) == len(sensor.response_function)
    assert all(len(row) == 621 for row in matrix)
    assert max(max(row) for row in matrix) <= 1.0


def test_get_response_matrix_step_scaling():
    """测试响应矩阵随采样步长的缩放关系。"""
    sensor = TCS3448()
    matrix_step1 = np.array(get_response_matrix(sensor, 400, 410, 1))
    matrix_step2 = np.array(get_response_matrix(sensor, 400, 410, 2))

    # 步长翻倍时，每个离散积分项也应翻倍
    assert np.allclose(matrix_step2, 2.0 * matrix_step1[:, ::2])


def test_get_response_matrix_validation():
    """测试响应矩阵的非法输入检查。"""
    sensor = TCS3448()

    for args in [(380, 1000, 0), (1000, 380, 1)]:
        try:
            get_response_matrix(sensor, *args)
        except ValueError:
            continue
        raise AssertionError("应当抛出 ValueError")


def test_calculate_real_light_exact():
    """测试可精确求解的光谱重建。"""
    sensor = SimpleSensor()
    sensor_output = {"A": 2.0, "B": 3.0}

    original_light = Light(400, 401, 1)
    original_light.set_intensity_by_wave_length(400, 2.0)
    original_light.set_intensity_by_wave_length(401, 3.0)

    real_light = calculate_real_light(
        sensor,
        sensor_output,
        400,
        401,
        1,
        lower_bound=0,
        upper_bound=10,
    )

    # 精确可解情况下应还原原始光强
    assert real_light.wavelengths == [400, 401]
    assert np.isclose(real_light.get_intensity(400), 2.0)
    assert np.isclose(real_light.get_intensity(401), 3.0)

    plot_multiple(
        [original_light, real_light],
        str(VISUALIZE_DIR / "spectral_reconstruction_exact.png"),
        labels=["original", "reconstructed"],
        kind="light",
    )


def test_calculate_real_light_with_tcs3448():
    """测试 TCS3448 传感器输出光谱重建的投影一致性。"""
    sensor = TCS3448()
    light = Light(400, 800, 1)
    light.init_flat_intensity(1.0)

    sensor.input(light)
    sensor_output = sensor.output()

    real_light = calculate_real_light(
        sensor,
        sensor_output,
        400,
        800,
        1,
    )

    assert len(real_light.wavelengths) == 401
    assert np.all(np.isfinite(list(real_light.intensity.values())))

    matrix = np.array(get_response_matrix(sensor, 400, 800, 1))
    channels = list(sensor.response_function.keys())
    # 去除增益和积分时间影响后的传感器输出
    b = np.array(
        [
            sensor_output[channel]
            / (sensor.gain * sensor.channel_integral_times[channel])
            for channel in channels
        ]
    )
    x = np.array(
        [real_light.intensity[wavelength] for wavelength in real_light.wavelengths]
    )

    # 重建光谱的投影应与传感器输出一致
    assert np.allclose(matrix @ x, b, atol=1e-6)

    plot_multiple(
        [light, real_light],
        str(VISUALIZE_DIR / "spectral_reconstruction_tcs3448.png"),
        labels=["original", "reconstructed"],
        kind="light",
    )


def test_calculate_real_light_validation():
    """测试光谱重建的非法输入检查。"""
    sensor = SimpleSensor()

    try:
        calculate_real_light(sensor, {"A": 1.0}, 400, 401, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("缺少通道输出时应当抛出 ValueError")

    sensor.gain = 0

    try:
        calculate_real_light(sensor, {"A": 1.0, "B": 2.0}, 400, 401, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("增益非法时应当抛出 ValueError")


if __name__ == "__main__":
    test_get_response_matrix_basic()
    test_get_response_matrix_step_scaling()
    test_get_response_matrix_validation()
    test_calculate_real_light_exact()
    test_calculate_real_light_with_tcs3448()
    test_calculate_real_light_validation()
    print("所有测试通过！")
