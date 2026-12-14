import random

from domain.dataset import GasDataset
from domain.experiment_object import Gas, Light, GasAbsorptionCell
from domain.sensor import TCS3448
from experiment.algorithm import Algorithm


def create_random_light(
    min_wave_length: int = 400,
    max_wave_length: int = 800,
    step: float = 1.0,
    intensity_range: tuple[float, float] = (0.9, 1.0),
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
