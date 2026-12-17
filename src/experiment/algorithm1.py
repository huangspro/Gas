import numpy as np

from domain.experiment_object import Gas, Light
from domain.sensor import Sensor
from experiment.algorithm import Algorithm
from utils.math import least_squares
from utils.meta import LN10, PPM_TO_MOL_PER_LITER


class GasConcentrationAlgorithm(Algorithm):
    """基于光谱吸收特性的气体浓度反演算法。"""

    def __init__(
        self,
        gases: list[Gas],
        sensor: Sensor,
        reference_light: Light,
        optical_path_length: float = 1.0,
        lower_bound: float | np.ndarray = 0.0,
        upper_bound: float | np.ndarray = np.inf,
    ) -> None:
        super().__init__("GasConcentrationAlgorithm")

        self.gases = gases
        self.sensor = sensor
        self.reference_light = reference_light

        self.optical_path_length = optical_path_length
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound

        self.channels = list(sensor.channel_ranges)

        self.S = np.zeros(
            (len(self.channels), len(gases)),
            dtype=float,
        )

        # 计算无气体时的参考输出，完成后恢复传感器输入。
        old_input = sensor.sensor_input
        sensor.input(reference_light)
        self.reference_output = sensor.output().copy()
        sensor.input(old_input)

        self.generate_sensitivity_matrix()

    def generate_sensitivity_matrix(self) -> None:
        """生成考虑光源和传感器响应的灵敏度矩阵。"""

        for i, channel in enumerate(self.channels):
            response = self.sensor.response_function[channel]

            wavelengths = np.array(list(response), dtype=float)
            weights = np.array(list(response.values()), dtype=float)

            intensity = np.array(
                [self.reference_light.get_intensity(wl) for wl in wavelengths]
            )

            weights *= intensity

            for j, gas in enumerate(self.gases):
                epsilon = np.array([gas.get_epsilon(wl) for wl in wavelengths])

                valid = np.isfinite(epsilon) & (epsilon >= 0) & (weights > 0)

                if not np.any(valid):
                    raise ValueError(f"{gas.name} 在通道 {channel} 内没有有效光谱数据")

                w = weights[valid]
                e = epsilon[valid]

                if np.sum(w) <= 0:
                    raise ValueError(f"通道 {channel} 的有效光强为零")

                self.S[i, j] = np.sum(w * e) / np.sum(w)

        # 转换为自然对数形式，并将 ppm 与 m 转换为 mol/L 与 cm。
        self.S *= LN10 * PPM_TO_MOL_PER_LITER * self.optical_path_length * 100.0

    def output(self) -> dict[str, float]:
        """反演气体浓度。"""

        if not self.al_input:
            raise ValueError("算法输入数据不能为空")

        for channel in self.channels:
            if channel not in self.al_input:
                raise ValueError(f"缺少通道输出: {channel}")

        Y = np.array(
            [self.al_input[channel] for channel in self.channels],
            dtype=float,
        )

        Y0 = np.array(
            [self.reference_output[channel] for channel in self.channels],
            dtype=float,
        )

        if not np.all(np.isfinite(Y)) or not np.all(np.isfinite(Y0)):
            raise ValueError("传感器输出包含无效数据")

        if np.any(Y <= 0) or np.any(Y0 <= 0):
            raise ValueError("传感器输出必须大于零")

        # 计算各通道吸光度。
        A = -np.log(Y / Y0)

        # 约束最小二乘求解。
        X = least_squares(
            self.S,
            A,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
        )

        self.al_output = {gas.name: float(x) for gas, x in zip(self.gases, X)}

        return self.al_output
