import random

from domain.dataset import GasDataset
from domain.experiment_object import Gas, Light, GasAbsorptionCell
from domain.sensor import TCS3448
from experiment.algorithm import Algorithm


import random
import numpy as np
from scipy.ndimage import gaussian_filter1d


def create_random_light(
    min_wave_length: int = 400,
    max_wave_length: int = 800,
    step: float = 1.0,
    intensity_range: tuple[float, float] = (0.9, 1.0),
    sigma: float = 10.0,
) -> Light:

    light = Light(
        min_wave_length=min_wave_length,
        max_wave_length=max_wave_length,
        step=step,
    )

    count = int((max_wave_length - min_wave_length) / step)

    # 生成原始随机光谱
    intensities = np.random.uniform(
        *intensity_range,
        size=count + 1,
    )

    # 高斯平滑
    intensities = gaussian_filter1d(
        intensities,
        sigma=sigma,
    )

    for index, intensity in enumerate(intensities):
        wave_length = min_wave_length + index * step

        light.set_intensity_by_wave_length(
            wave_length,
            float(intensity),
        )

    return light


class FakeAlgorithm(Algorithm):
    """用于测试流程的虚假算法。"""

    def __init__(self, name: str = "Fake Algorithm") -> None:
        super().__init__(name)

    def output(self) -> dict[str, float]:
        """模拟算法执行并返回气体浓度。"""

        gas_names = [
            "NO2",
            "NO",
            "CO2",
            "CO",
            "CH4",
            "H2S",
            "SO2",
            "H2CO",
        ]

        # 模拟算法根据输入计算结果
        input_sum = sum(self.al_input.values())

        self.al_output = {
            gas_name: round(input_sum * (i + 1) * 0.01, 4)
            for i, gas_name in enumerate(gas_names)
        }

        return self.al_output


def create_fake_algorithm():
    return FakeAlgorithm()
