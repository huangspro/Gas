"""用于创建光源和测试算法的工厂函数。"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from domain.experiment_object import Light
from experiment.algorithm import Algorithm


def create_random_light(
    min_wave_length: int = 400,
    max_wave_length: int = 800,
    step: float = 1.0,
    intensity_range: tuple[float, float] = (0.5, 0.9),
    sigma: float = 10.0,
) -> Light:
    """创建具有自然波动特征的随机光谱。"""

    light = Light(
        min_wave_length=min_wave_length, max_wave_length=max_wave_length, step=step
    )

    count = int(round((max_wave_length - min_wave_length) / step)) + 1

    # 生成低频随机变化
    coarse_count = max(2, int(count / sigma))

    coarse_intensities = np.random.uniform(*intensity_range, size=coarse_count)

    # 插值到完整波长网格
    intensities = np.interp(
        np.linspace(0, coarse_count - 1, count),
        np.arange(coarse_count),
        coarse_intensities,
    )

    # 加入局部随机扰动
    noise = np.random.normal(
        0, (intensity_range[1] - intensity_range[0]) * 0.05, size=count
    )

    intensities += noise

    # 限制光强范围
    intensities = np.clip(intensities, *intensity_range)

    for index, intensity in enumerate(intensities):
        wave_length = min_wave_length + index * step

        light.set_intensity_by_wave_length(wave_length, float(intensity))

    return light


class FakeAlgorithm(Algorithm):
    """用于测试评估流程的虚拟算法。"""

    def __init__(self, name: str = "Fake Algorithm") -> None:
        """初始化虚拟算法。

        Args:
            name: 算法显示名称。
        """
        super().__init__(name)

    def output(self) -> dict[str, float]:
        """根据输入值返回虚拟的气体浓度。

        Returns:
            气体名称到模拟浓度的映射。

        Example:
            algorithm.input({"F1": 1.0})
            result = algorithm.output()
        """
        gas_names: list[str] = [
            "NO2",
            "NO",
            "CO2",
            "CO",
            "CH4",
            "H2S",
            "SO2",
            "H2CO",
        ]

        # 将所有传感器输入求和作为简单的模拟响应。
        input_sum: float = sum(self.al_input.values())

        # 为每种气体生成确定性的虚拟浓度。
        self.al_output = {
            gas_name: round(input_sum * (i + 1) * 0.01, 4)
            for i, gas_name in enumerate(gas_names)
        }

        return self.al_output


def create_fake_algorithm() -> FakeAlgorithm:
    """创建 FakeAlgorithm 实例。

    Returns:
        新的 FakeAlgorithm 对象。

    Example:
        algorithm = create_fake_algorithm()
    """
    return FakeAlgorithm()
