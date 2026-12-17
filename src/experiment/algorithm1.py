import numpy as np

from domain.experiment_object import Gas
from domain.sensor import Sensor
from experiment.algorithm import Algorithm
from utils.math import least_squares


class GasConcentrationAlgorithm(Algorithm):
    """基于光谱吸收特性的气体浓度反演算法。"""

    def __init__(
        self,
        gases: list[Gas],
        sensor: Sensor,
        lower_bound: float | np.ndarray = 0.0,
        upper_bound: float | np.ndarray = np.inf,
    ) -> None:
        super().__init__("GasConcentrationAlgorithm")

        self.gases: list[Gas] = gases
        self.sensor: Sensor = sensor
        self.channel_ranges: dict[str, tuple[float, float]] = sensor.channel_ranges
        self.lower_bound: float | np.ndarray = lower_bound
        self.upper_bound: float | np.ndarray = upper_bound
        self.S: np.ndarray = np.zeros(
            (len(self.channel_ranges), len(self.gases)),
            dtype=float,
        )

        self.generate_sensitivity_matrix()

    def generate_sensitivity_matrix(self) -> None:
        """生成气体吸光系数积分矩阵。"""

        for i, (channel, (min_wl, max_wl)) in enumerate(self.channel_ranges.items()):
            wavelengths: np.ndarray = np.arange(min_wl, max_wl + 1, 1.0)

            for j, gas in enumerate(self.gases):
                epsilon: np.ndarray = np.array(
                    [gas.get_epsilon(float(wl)) for wl in wavelengths], dtype=float
                )

                epsilon[epsilon == -1] = np.nan

                valid: np.ndarray = np.isfinite(epsilon[:-1]) & np.isfinite(epsilon[1:])

                if not np.any(valid):
                    raise ValueError(
                        f"气体 {gas.name} 在通道 {channel} 内没有有效光谱数据"
                    )

                self.S[i, j] = np.sum(
                    (epsilon[:-1][valid] + epsilon[1:][valid])
                    / 2
                    * np.diff(wavelengths)[valid]
                )

    def output(self) -> dict[str, float]:
        """反演气体浓度。"""

        sensor_output: dict[str, float] = self.sensor.sensor_output

        if not sensor_output:
            raise ValueError("传感器输出数据不能为空")

        channels: list[str] = list(self.channel_ranges)

        if any(channel not in sensor_output for channel in channels):
            raise ValueError("传感器通道数据不完整")

        Y: np.ndarray = np.array(
            [sensor_output[channel] for channel in channels],
            dtype=float,
        )

        if not np.all(np.isfinite(Y)):
            raise ValueError("传感器输出包含无效数据")

        X: np.ndarray = least_squares(
            self.S.T @ self.S,
            self.S.T @ Y,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
        )

        self.al_output: dict[str, float] = {
            gas.name: float(x) for gas, x in zip(self.gases, X)
        }

        return self.al_output
