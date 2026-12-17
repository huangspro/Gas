import numpy as np
import numpy.typing as npt

from domain.experiment_object import Gas, Light
from domain.sensor import Sensor
from experiment.algorithm import Algorithm
from utils.math import least_squares
from utils.meta import LN10


class GasConcentrationAlgorithm(Algorithm):
    """基于光谱吸收的多组分气体浓度反演算法

    Attributes:
        gases: 待估计的气体列表
        sensor: 光谱传感器对象
        reference_light: 无气体时的参考光源
        optical_path_length: 光程长度，单位 m
        lower_bound: 各气体浓度的下界，单位 mol/L
        upper_bound: 各气体浓度的上界，单位 mol/L
        channels: 传感器通道名称列表
        S: 灵敏度矩阵，描述各气体浓度对各通道吸光度的影响
        reference_output: 无气体时各传感器通道的参考输出
    """

    def __init__(
        self,
        gases: list[Gas],
        sensor: Sensor,
        reference_light: Light,
        optical_path_length: float = 1.0,
        lower_bound: float | npt.NDArray[np.float64] = 0.0,
        upper_bound: float | npt.NDArray[np.float64] = np.inf,
    ) -> None:
        """初始化气体浓度反演算法

        Args:
            gases: 需要检测的气体对象列表
            sensor: 用于测量各波长光强的传感器
            reference_light: 无气体吸收时的参考光源
            optical_path_length: 光在气体中的传播距离，单位 m
            lower_bound: 气体浓度的下界，默认不小于零
            upper_bound: 气体浓度的上界，默认不限制

        Notes:
            初始化时首先测量无气体条件下的参考输出 Y0，
            随后根据光源、传感器和气体的光谱特性构建灵敏度矩阵 S
        """
        super().__init__("GasConcentrationAlgorithm")

        self.gases: list[Gas] = gases
        self.sensor: Sensor = sensor
        self.reference_light: Light = reference_light

        self.optical_path_length: float = optical_path_length
        self.lower_bound: float | npt.NDArray[np.float64] = lower_bound
        self.upper_bound: float | npt.NDArray[np.float64] = upper_bound

        # 每个通道对应一个独立的光谱测量结果
        self.channels: list[str] = list(sensor.channel_ranges)

        # S 的行对应传感器通道，列对应待检测气体
        # S[i, j] 表示第 j 种气体浓度对第 i 个通道吸光度的影响系数
        self.S: npt.NDArray[np.float64] = np.zeros(
            (len(self.channels), len(gases)),
            dtype=float,
        )

        # 保存各通道的有效光谱权重和气体吸光系数，用于记录离散光谱数据
        self._channel_data: list[
            tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
        ] = []

        # 获取无气体时的参考输出 Y0，作为后续计算吸光度的基准
        # Beer-Lambert 定律需要比较入射光强与透射光强，因此必须保存参考输出
        old_input: object = sensor.sensor_input
        sensor.input(reference_light)
        self.reference_output: dict[str, float] = sensor.output().copy()

        # 恢复传感器原来的输入，避免初始化过程改变外部传感器状态
        sensor.input(old_input)

        # 根据光源光谱、传感器响应和气体吸收光谱计算理论灵敏度矩阵 S
        self.generate_sensitivity_matrix()

    def set_optical_path_length(self, optical_path_length: float) -> None:
        """设置光程长度并重新计算灵敏度矩阵

        Args:
            optical_path_length: 新的光程长度，单位 m

        Raises:
            ValueError: 当光程长度为负数时抛出

        Notes:
            根据 Beer-Lambert 定律，吸光度与光程长度成正比，
            因此修改光程后需要重新计算灵敏度矩阵 S
        """
        if optical_path_length < 0:
            raise ValueError("optical_path_length 不能小于 0")

        self.optical_path_length = optical_path_length
        self.generate_sensitivity_matrix()

    def generate_sensitivity_matrix(self) -> None:
        """根据光谱数据生成理论灵敏度矩阵 S

        Notes:
            对于第 i 个通道和第 j 种气体，首先计算光源与传感器
            响应共同决定的光谱权重：

                w_i(λ) = R_i(λ) * I0(λ)

            然后计算该通道内气体吸光系数的加权平均值：

                ε_ij = ∫[w_i(λ) * ε_j(λ)] dλ / ∫w_i(λ) dλ

            最终根据 Beer-Lambert 定律构建灵敏度矩阵：

                S_ij = ln(10) * L_cm * ε_ij

            其中，R_i 为传感器响应函数，I0 为参考光源光强，
            ε_j 为气体的十进制摩尔吸光系数，L_cm 为以 cm 表示的光程

            最终建立线性模型：

                A = S @ X

            其中，A 为吸光度向量，X 为气体浓度向量
        """
        # 初始化灵敏度矩阵，矩阵行数为通道数量，列数为气体数量
        self.S = np.zeros((len(self.channels), len(self.gases)), dtype=float)

        self._channel_data = []

        for i, channel in enumerate(self.channels):
            # 获取当前通道的光谱响应函数 R_i(λ)
            response: dict[float, float] = self.sensor.response_function[channel]

            # 获取当前通道参与计算的波长采样点
            wavelengths: npt.NDArray[np.float64] = np.array(list(response), dtype=float)

            # 获取传感器在各波长处的响应值 R_i(λ)
            weights: npt.NDArray[np.float64] = np.array(
                list(response.values()), dtype=float
            )

            # 获取参考光源在各波长处的光强 I0(λ)
            intensity: npt.NDArray[np.float64] = np.array(
                [self.reference_light.get_intensity(wl) for wl in wavelengths],
                dtype=float,
            )

            # 综合考虑光源光谱和传感器响应，计算各波长的有效权重
            # 权重越大，表示该波长对当前通道测量结果的贡献越大
            weights *= intensity

            # 只保留光源强度与传感器响应乘积大于零的波长
            positive: npt.NDArray[np.bool_] = weights > 0

            if not np.any(positive):
                raise ValueError(f"通道 {channel} 的有效光强为零")

            # eps[k, j] 表示第 j 种气体在第 k 个波长处的摩尔吸光系数
            eps: npt.NDArray[np.float64] = np.zeros(
                (len(wavelengths), len(self.gases)), dtype=float
            )

            for j, gas in enumerate(self.gases):
                # 获取当前气体在当前通道各波长采样点处的吸光系数
                epsilon: npt.NDArray[np.float64] = np.array(
                    [gas.get_epsilon(wl) for wl in wavelengths], dtype=float
                )

                # 有效吸光系数必须是有限数值且不小于零
                valid: npt.NDArray[np.bool_] = np.isfinite(epsilon) & (epsilon >= 0)

                if not np.any(valid & positive):
                    raise ValueError(f"{gas.name} 在通道 {channel} 内没有有效光谱数据")

                # 将无效光谱数据对应的吸光系数设置为零
                eps[:, j] = np.where(valid, epsilon, 0.0)

            # 仅保留有效光强对应的波长及其气体吸光系数
            w: npt.NDArray[np.float64] = weights[positive]
            e: npt.NDArray[np.float64] = eps[positive]

            # 保存当前通道的有效权重和吸光系数数据
            self._channel_data.append((w, e))

            # 计算每种气体在当前通道内的光谱加权平均吸光系数
            # 这不是直接对吸光系数积分，而是考虑光源和传感器响应后的加权平均
            for j in range(len(self.gases)):
                self.S[i, j] = np.sum(w * e[:, j]) / np.sum(w)

        # 将十进制摩尔吸光系数转换为自然对数吸光度对应的灵敏度
        # LN10 完成 log10 到 ln 的转换，100 将光程单位从 m 转换为 cm
        self.S *= LN10 * self.optical_path_length * 100.0

    def output(self) -> dict[str, float]:
        """根据传感器实际输出反演各组分气体浓度

        Returns:
            气体名称到估计浓度的映射，浓度单位为 mol/L

        Raises:
            ValueError: 当输入数据为空、不完整或包含无效数值时抛出

        Notes:
            首先利用实际输出 Y 和参考输出 Y0 计算各通道吸光度：

                A_i = -ln(Y_i / Y0_i)

            然后建立多组分气体吸收模型：

                S @ X ≈ A

            由于测量噪声和模型误差，方程组通常不能严格成立，
            因此采用带上下界约束的线性最小二乘法求解：

                X* = argmin ||S @ X - A||_2²

            其中 X 为待求解的气体浓度向量
        """
        if not self.al_input:
            raise ValueError("算法输入数据不能为空")

        # 检查实际测量结果是否包含所有预期的传感器通道
        for channel in self.channels:
            if channel not in self.al_input:
                raise ValueError(f"缺少通道输出: {channel}")

        # Y 为含气体条件下传感器各通道的实际测量输出
        Y: npt.NDArray[np.float64] = np.array(
            [self.al_input[channel] for channel in self.channels], dtype=float
        )

        # Y0 为初始化阶段记录的无气体条件下各通道的参考输出
        Y0: npt.NDArray[np.float64] = np.array(
            [self.reference_output[channel] for channel in self.channels], dtype=float
        )

        # 确保实际测量值和参考值均为有限数值
        if not np.all(np.isfinite(Y)) or not np.all(np.isfinite(Y0)):
            raise ValueError("传感器输出包含无效数据")

        # 计算吸光度需要对 Y/Y0 取对数，因此两个输出都必须大于零
        if np.any(Y <= 0) or np.any(Y0 <= 0):
            raise ValueError("传感器输出必须大于零")

        # 根据 Beer-Lambert 定律计算实际测量吸光度 A
        # A[i] 表示第 i 个传感器通道测得的实际吸光度
        # 注意：A 来自传感器测量值 Y 和参考值 Y0，而不是由气体光谱直接计算
        A: npt.NDArray[np.float64] = -np.log(Y / Y0)

        # 根据 S @ X ≈ A 建立浓度反演问题
        # 使用带浓度上下界约束的最小二乘法，求解使 ||S @ X - A||² 最小的 X
        X: npt.NDArray[np.float64] = least_squares(
            self.S,
            A,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
        )

        # 将反演得到的浓度向量转换为气体名称与浓度值的映射
        self.al_output: dict[str, float] = {
            gas.name: float(x) for gas, x in zip(self.gases, X)
        }

        return self.al_output
