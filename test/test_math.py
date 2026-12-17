"""最小二乘和光谱重建辅助函数的测试。"""

import numpy as np

from domain.factory import create_random_light
from domain.sensor import TCS3448
from utils.math import least_squares
from utils.spectral_recontruction import calculate_real_light
from utils.visualize import plot_multiple


def test_least_squares():
    """测试最小二乘求解器。

    Example:
        test_least_squares()
    """
    # 2x2 线性方程组
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    Y = np.array([5.0, 11.0])
    solution = least_squares(X, Y)
    assert np.allclose(solution, [1.0, 2.0])


def test_get_response_matrix():
    """测试由传感器输出反演光谱的完整流程。"""
    tcs3448 = TCS3448()
    fake_light_in = create_random_light(300, 900, 1, (0, 0.9))
    tcs3448.input(fake_light_in)
    tcs3448.output()
    # 根据传感器输出重建光谱
    predict_light_out = calculate_real_light(
        tcs3448,
        tcs3448.sensor_output,
        300,
        900,
        1,
        lower_bound=0,
        upper_bound=0.9,
    )
    assert len(predict_light_out.wavelengths) == 601
    assert np.all(np.isfinite(list(predict_light_out.intensity.values())))
    plot_multiple(
        [fake_light_in, predict_light_out],
        "/home/hhy/hhy-data/Python/Gas/data/visualize/test_math.png",
        kind="light",
    )


if __name__ == "__main__":
    test_least_squares()
    test_get_response_matrix()
