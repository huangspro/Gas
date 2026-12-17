"""基于光谱吸收的气体浓度反演算法。"""

import numpy as np

from domain.experiment_object import Gas, Light
from domain.sensor import Sensor
from experiment.algorithm import Algorithm
from utils.math import least_squares
from utils.meta import LN10


class GasConcentrationAlgorithm(Algorithm):
    """基于光谱吸收的气体浓度反演算法。

    Attributes:
        gases: 待估计的气体列表。
        sensor: 光谱传感器对象。
        reference_light: 无气体时的参考光源。
        optical_path_length: 光程长度，单位为 m。
        lower_bound: 浓度下界。
        upper_bound: 浓度上界。
        channels: 传感器通道名称。
        S: 线性灵敏度矩阵。
    """

    def __init__(
        self,
        gases: list[Gas],
        sensor: Sensor,
        reference_light: Light,
        optical_path_length: float = 1.0,
        lower_bound: float | np.ndarray = 0.0,
        upper_bound: float | np.ndarray = np.inf,
    ) -> None:
        """初始化气体浓度算法。

        Args:
            gases: 待估计的气体列表。
            sensor: 光谱传感器对象。
            reference_light: 未经过气体吸收的入射光。
            optical_path_length: 光程长度，单位为 m。
            lower_bound: 浓度下界。
            upper_bound: 浓度上界。

        Example:
            algorithm = GasConcentrationAlgorithm(
                gases,
                sensor,
                reference_light,
                optical_path_length=1.0,
            )
        """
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

        # 计算无气体时的参考输出，然后恢复传感器输入。
        old_input = sensor.sensor_input
        sensor.input(reference_light)
        self.reference_output = sensor.output().copy()
        sensor.input(old_input)

        self.generate_sensitivity_matrix()

    def set_optical_path_length(self, optical_path_length: float) -> None:
        """设置光程长度并重建灵敏度矩阵。

        Args:
            optical_path_length: 新的光程长度，单位为 m。

        Raises:
            ValueError: 当光程长度为负数时抛出。

        Example:
            algorithm.set_optical_path_length(2.5)
        """
        if optical_path_length < 0:
            raise ValueError("optical_path_length 不能小于 0")

        self.optical_path_length = optical_path_length
        self.generate_sensitivity_matrix()

    def generate_sensitivity_matrix(self) -> None:
        """结合光强和传感器响应构建线性灵敏度矩阵。"""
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

            # 用参考光强对传感器响应加权。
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

                # 气体没有数据的位置吸光系数取零。
                eps[:, j] = np.where(valid, epsilon, 0.0)

            # 只保留光强为正的波长。
            w = weights[positive]
            e = eps[positive]

            self._channel_data.append((w, e))

            # 保存光强加权后的平均吸光系数。
            for j in range(len(self.gases)):
                self.S[i, j] = np.sum(w * e[:, j]) / np.sum(w)

        # 将吸光系数转换为自然对数吸光度（单位 mol/L 和 cm）。
        self.S *= LN10 * self.optical_path_length * 100.0

    def _model_absorbance(self, concentrations: np.ndarray) -> np.ndarray:
        """计算给定浓度下各通道的理论吸光度。

        Args:
            concentrations: 气体浓度，单位为 mol/L。

        Returns:
            各传感器通道的理论吸光度。
        """
        absorbance = np.zeros(len(self.channels), dtype=float)
        path_cm = self.optical_path_length * 100.0

        for i, (w, e) in enumerate(self._channel_data):
            exponent = LN10 * path_cm * (e @ concentrations)
            transmittance = np.sum(w * np.exp(-exponent)) / np.sum(w)
            absorbance[i] = -np.log(max(float(transmittance), 1e-300))

        return absorbance

    def _model_jacobian(self, concentrations: np.ndarray) -> np.ndarray:
        """计算模型吸光度对浓度的雅可比矩阵。

        Args:
            concentrations: 气体浓度，单位为 mol/L。

        Returns:
            形状为 (通道数, 气体数) 的雅可比矩阵。
        """
        jacobian = np.zeros(
            (len(self.channels), len(self.gases)),
            dtype=float,
        )
        path_cm = self.optical_path_length * 100.0

        for i, (w, e) in enumerate(self._channel_data):
            exponent = LN10 * path_cm * (e @ concentrations)
            # 用于求导的吸收光强权重。
            weighted = w * np.exp(-exponent)
            jacobian[i, :] = (
                LN10 * path_cm * (weighted @ e) / np.sum(weighted)
            )

        return jacobian

    def output(self) -> dict[str, float]:
        """根据传感器输出值反演气体浓度。

        Returns:
            气体名称到估计浓度（mol/L）的映射。

        Raises:
            ValueError: 输入数据为空、不完整或无效时抛出。

        Example:
            algorithm.input(sensor_output)
            result = algorithm.output()
        """
        if not self.al_input:
            raise ValueError("算法输入数据不能为空")

        # 检查每个预期的传感器通道是否都存在。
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

        # 计算每个通道的吸光度。
        A = -np.log(Y / Y0)

        # 使用线性解作为初始猜测值。
        X = least_squares(
            self.S,
            A,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
        )

        # 使用高斯-牛顿迭代对精确非线性模型进行修正。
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

            # 浓度估计收敛时停止迭代。
            if np.allclose(X_new, X, rtol=1e-6, atol=1e-8):
                X = X_new
                break

            X = X_new

        self.al_output = {gas.name: float(x) for gas, x in zip(self.gases, X)}

        return self.al_output
