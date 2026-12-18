"""用于创建光源和测试算法的工厂函数。"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from domain.experiment_object import Light
from experiment.algorithm import Algorithm


def create_random_light(
    min_wave_length: int = 400,
    max_wave_length: int = 800,
    step: float = 1.0,
    intensity_range: tuple[float, float] = (0.9, 1.0),
    sigma: float = 10.0,
) -> Light:
    """创建经过平滑的随机光谱。

    Args:
        min_wave_length: 最小波长，单位为 nm。
        max_wave_length: 最大波长，单位为 nm。
        step: 波长采样间隔，单位为 nm。
        intensity_range: 随机光强值的上下界。
        sigma: 高斯平滑使用的标准差。

    Returns:
        包含生成光谱的 Light 对象。

    Example:
        light = create_random_light(400, 800, 1.0)
    """
    light: Light = Light(
        min_wave_length=min_wave_length,
        max_wave_length=max_wave_length,
        step=step,
    )

    # 加入微小容差，避免漏掉最后一个网格点。
    count: int = int((max_wave_length - min_wave_length) / step + 1e-9)

    # 生成原始随机光强。
    intensities: np.ndarray = np.random.uniform(
        *intensity_range,
        size=count + 1,
    )

    # 平滑光谱使其更加自然。
    intensities: np.ndarray = gaussian_filter1d(
        intensities,
        sigma=sigma,
    )

    # 将生成的光强填入 Light 对象。
    for index, intensity in enumerate(intensities):
        wave_length: float = min_wave_length + index * step

        light.set_intensity_by_wave_length(
            wave_length,
            float(intensity),
        )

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
