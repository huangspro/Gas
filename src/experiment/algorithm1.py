import numpy as np

from domain.experiment_object import Gas, Light
from domain.sensor import Sensor
from experiment.algorithm import Algorithm
from utils.math import least_squares
from utils.meta import LN10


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
        self._channel_data: list[tuple[np.ndarray, np.ndarray]] = []

        # 计算无气体时的参考输出，完成后恢复传感器输入。
        old_input = sensor.sensor_input
        sensor.input(reference_light)
        self.reference_output = sensor.output().copy()
        sensor.input(old_input)

        self.generate_sensitivity_matrix()

    def set_optical_path_length(self, optical_path_length: float) -> None:
        """设置光程并重新生成灵敏度矩阵。"""
        if optical_path_length < 0:
            raise ValueError("optical_path_length 不能小于 0")

        self.optical_path_length = optical_path_length
        self.generate_sensitivity_matrix()

    def generate_sensitivity_matrix(self) -> None:
        """生成考虑光源和传感器响应的灵敏度矩阵。"""

        self.S = np.zeros(
            (len(self.channels), len(self.gases)),
            dtype=float,
        )
        self._channel_data = []

        for i, channel in enumerate(self.channels):
            response = self.sensor.response_function[channel]

            wavelengths = np.array(list(response), dtype=float)
            weights = np.array(list(response.values()), dtype=float)

            intensity = np.array(
                [self.reference_light.get_intensity(wl) for wl in wavelengths]
            )

            weights *= intensity
            positive = weights > 0

            if not np.any(positive):
                raise ValueError(f"通道 {channel} 的有效光强为零")

            eps = np.zeros((len(wavelengths), len(self.gases)), dtype=float)

            for j, gas in enumerate(self.gases):
                epsilon = np.array([gas.get_epsilon(wl) for wl in wavelengths])
                valid = np.isfinite(epsilon) & (epsilon >= 0)

                if not np.any(valid & positive):
                    raise ValueError(f"{gas.name} 在通道 {channel} 内没有有效光谱数据")

                eps[:, j] = np.where(valid, epsilon, 0.0)

            w = weights[positive]
            e = eps[positive]

            self._channel_data.append((w, e))

            for j in range(len(self.gases)):
                self.S[i, j] = np.sum(w * e[:, j]) / np.sum(w)

        self.S *= LN10 * self.optical_path_length * 100.0

    def _model_absorbance(self, concentrations: np.ndarray) -> np.ndarray:
        """计算给定浓度下的理论通道吸光度。"""
        absorbance = np.zeros(len(self.channels), dtype=float)
        path_cm = self.optical_path_length * 100.0

        for i, (w, e) in enumerate(self._channel_data):
            exponent = LN10 * path_cm * (e @ concentrations)
            transmittance = np.sum(w * np.exp(-exponent)) / np.sum(w)
            absorbance[i] = -np.log(max(float(transmittance), 1e-300))

        return absorbance

    def _model_jacobian(self, concentrations: np.ndarray) -> np.ndarray:
        """计算理论吸光度对浓度的雅可比矩阵。"""
        jacobian = np.zeros(
            (len(self.channels), len(self.gases)),
            dtype=float,
        )
        path_cm = self.optical_path_length * 100.0

        for i, (w, e) in enumerate(self._channel_data):
            exponent = LN10 * path_cm * (e @ concentrations)
            weighted = w * np.exp(-exponent)
            jacobian[i, :] = (
                LN10 * path_cm * (weighted @ e) / np.sum(weighted)
            )

        return jacobian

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

        # 线性结果作为初值，再用高斯-牛顿迭代修正非线性误差。
        X = least_squares(
            self.S,
            A,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
        )

        for _ in range(5):
            A_model = self._model_absorbance(X)
            jacobian = self._model_jacobian(X)
            rhs = A - A_model + jacobian @ X

            X_new = least_squares(
                jacobian,
                rhs,
                lower_bound=self.lower_bound,
                upper_bound=self.upper_bound,
            )

            if np.allclose(X_new, X, rtol=1e-6, atol=1e-8):
                X = X_new
                break

            X = X_new

        self.al_output = {gas.name: float(x) for gas, x in zip(self.gases, X)}

        return self.al_output
