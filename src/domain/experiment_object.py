"""气体光谱、光源和气体吸收池的核心领域对象。"""

import math
from bisect import bisect_left

from utils.meta import LN10


class Gas:
    """表示气体及其光谱吸收特性。

    Attributes:
        name: 气体名称。
        concentration: 气体浓度，单位为 mol/L。
        epsilon: 波长到摩尔吸光系数的映射。
        wavelengths: 有序波长列表。
    """

    def __init__(self, name: str, concentration: float) -> None:
        """初始化气体对象。

        Args:
            name: 气体名称。
            concentration: 气体浓度，单位为 mol/L。
        """
        self.name: str = name
        self.concentration: float = concentration
        self.epsilon: dict[float, float] = {}
        self.wavelengths: list[float] = []

    def get_epsilon(self, wave_length: float) -> float:
        """获取指定波长处的摩尔吸光系数，支持插值。

        使用二分查找确定波长位置。若波长缺失但在数据范围内，则进行线性插值。

        Args:
            wave_length: 目标波长，单位为 nm。

        Returns:
            摩尔吸光系数，波长超出范围时返回 -1。

        Example:
            gas.set_epsilon(400, 1.0)
            gas.set_epsilon(500, 2.0)
            value = gas.get_epsilon(450)  # 1.5
        """
        if not self.wavelengths:
            return -1

        # 查找目标波长的插入位置。
        index: int = bisect_left(self.wavelengths, wave_length)

        # 波长存在时直接返回精确值。
        if index < len(self.wavelengths) and self.wavelengths[index] == wave_length:
            return self.epsilon[wave_length]

        # 不在可用波长范围外进行外推。
        if index == 0 or index == len(self.wavelengths):
            return -1

        # 获取相邻的两个波长及其数值。
        x1: float = self.wavelengths[index - 1]
        x2: float = self.wavelengths[index]

        y1: float = self.epsilon[x1]
        y2: float = self.epsilon[x2]

        # 在相邻两点之间进行线性插值。
        return y1 + (y2 - y1) * ((wave_length - x1) / (x2 - x1))

    def set_epsilon(self, wave_length: float, epsilon: float) -> bool:
        """设置指定波长的摩尔吸光系数。

        若波长已存在则更新数值，否则将其插入有序列表。

        Args:
            wave_length: 目标波长，单位为 nm。
            epsilon: 摩尔吸光系数。

        Returns:
            数值保存后返回 True。
        """
        # 使用二分查找确定插入位置。
        index: int = bisect_left(self.wavelengths, wave_length)

        # 插入新波长并保持列表有序。
        if index == len(self.wavelengths) or self.wavelengths[index] != wave_length:
            self.wavelengths.insert(index, wave_length)

        # 添加或更新吸光系数值。
        self.epsilon[wave_length] = epsilon

        return True


class Light:
    """表示波长上的光强分布。

    Attributes:
        min_wave_length: 最小波长，单位为 nm。
        max_wave_length: 最大波长，单位为 nm。
        step: 波长间隔，单位为 nm。
        is_flat: 光强分布是否以平坦方式初始化。
        intensity: 波长到光强的映射。
        wavelengths: 有序波长列表。
    """

    def __init__(
        self,
        min_wave_length: int,
        max_wave_length: int,
        step: float,
        is_flat: bool = False,
    ) -> None:
        """初始化光源对象。

        Args:
            min_wave_length: 最小波长，单位为 nm。
            max_wave_length: 最大波长，单位为 nm。
            step: 波长间隔，单位为 nm，必须大于 0。
            is_flat: 光强分布是否为平坦分布。

        Raises:
            ValueError: 步长无效或 min_wave_length > max_wave_length 时抛出。
        """
        if step <= 0:
            raise ValueError("step 必须大于 0")

        if min_wave_length > max_wave_length:
            raise ValueError("最小波长不能大于最大波长")

        self.min_wave_length: int = min_wave_length
        self.max_wave_length: int = max_wave_length
        self.step: float = step
        self.is_flat: bool = is_flat
        self.intensity: dict[float, float] = {}
        self.wavelengths: list[float] = []

    def init_flat_intensity(self, flat_intensity: float) -> None:
        """初始化平坦光强分布。

        为配置范围内的每个波长设置相同的光强。

        Args:
            flat_intensity: 均匀光强值。

        Example:
            light = Light(400, 600, 100)
            light.init_flat_intensity(2.0)
        """
        self.intensity.clear()
        self.wavelengths.clear()

        # 加入微小容差，整除时也能包含最后一个网格点。
        count: int = int(
            (self.max_wave_length - self.min_wave_length) / self.step + 1e-9
        )

        for index in range(count + 1):
            wave_length: float = self.min_wave_length + index * self.step
            self.intensity[wave_length] = flat_intensity
            self.wavelengths.append(wave_length)

        self.is_flat = True

    def set_intensity_by_wave_length(
        self, wave_length: float, intensity: float
    ) -> bool:
        """设置指定波长的光强。

        更新已有波长，或按有序顺序插入新波长。

        Args:
            wave_length: 目标波长，单位为 nm。
            intensity: 光强值。

        Returns:
            数值保存后返回 True。
        """
        # 如有需要，按有序顺序插入新波长。
        if wave_length not in self.intensity:
            index: int = bisect_left(self.wavelengths, wave_length)
            self.wavelengths.insert(index, wave_length)

        self.intensity[wave_length] = intensity
        return True

    def get_intensity(self, wave_length: float) -> float:
        """获取指定波长处的光强，支持线性插值。

        使用二分查找并在相邻波长之间线性插值，超出范围时返回 0。

        Args:
            wave_length: 目标波长，单位为 nm。

        Returns:
            光强值，波长超出范围时返回 0。

        Example:
            light = Light(400, 600, 100)
            light.init_flat_intensity(2.0)
            value = light.get_intensity(500)  # 2.0
        """
        if not self.wavelengths:
            return 0.0

        # 查找目标波长的插入位置。
        index: int = bisect_left(self.wavelengths, wave_length)

        # 波长存在时直接返回精确值。
        if index < len(self.wavelengths) and self.wavelengths[index] == wave_length:
            return self.intensity[wave_length]

        # 不在可用波长范围外进行外推。
        if index == 0 or index == len(self.wavelengths):
            return 0.0

        # 获取相邻的两个波长及其光强。
        x1: float = self.wavelengths[index - 1]
        x2: float = self.wavelengths[index]

        y1: float = self.intensity[x1]
        y2: float = self.intensity[x2]

        # 在相邻两点之间进行线性插值。
        return y1 + (y2 - y1) * ((wave_length - x1) / (x2 - x1))


class GasAbsorptionCell:
    """基于比尔-朗伯定律的气体吸收池。

    模拟光穿过混合气体后的透射光。

    Attributes:
        light_in: 输入光源对象。
        gas_list: 吸收池内的气体列表。
        light_path_distance: 光程长度，单位为 m。
        light_out: 吸收后的输出光源对象。
    """

    def __init__(
        self,
        light_in: Light,
        gas_list: list[Gas],
        light_path_distance: float,
    ) -> None:
        """初始化气体吸收池。

        Args:
            light_in: 输入光源对象。
            gas_list: 参与吸收的气体列表。
            light_path_distance: 光程长度，单位为 m。

        Raises:
            ValueError: 光程长度为负数时抛出。
        """
        if light_path_distance < 0:
            raise ValueError("light_path_distance 不能小于 0")

        self.light_in: Light = light_in
        self.gas_list: list[Gas] = gas_list
        self.light_path_distance: float = light_path_distance

        # 输出光使用与输入光相同的波长网格。
        self.light_out: Light = Light(
            self.light_in.min_wave_length,
            self.light_in.max_wave_length,
            self.light_in.step,
        )

    def forward(self) -> None:
        """计算穿过所有气体后的透射光谱。

        每个波长处使用比尔-朗伯定律：

            I(λ) = I0(λ) * 10^(-L_cm * Σ(εi(λ) * Ci,mol/L))

        其中：
            I(λ): 波长 λ 处的透射光强。
            I0(λ): 波长 λ 处的入射光强。
            L_cm: 光程长度，单位为 cm。
            εi(λ): 气体 i 在波长 λ 处的摩尔吸光系数。
            Ci,mol/L: 气体 i 的浓度，单位为 mol/L。

        Returns:
            None。结果保存在 self.light_out 中。

        Example:
            cell = GasAbsorptionCell(light, [gas1, gas2], 2.0)
            cell.forward()
            spectrum = cell.light_out
        """
        self.light_out.intensity.clear()
        self.light_out.wavelengths.clear()

        # 处理输入光谱中的每个波长。
        for wave_length in self.light_in.wavelengths:
            # 累加所有气体的吸收贡献。
            total_absorption: float = 0.0
            for gas in self.gas_list:
                epsilon = gas.get_epsilon(wave_length)

                # 跳过该气体数据范围之外的波长。
                if epsilon < 0:
                    continue

                total_absorption += epsilon * gas.concentration

            # 将光程长度从 m 转换为 cm。
            concentration_absorption = (
                total_absorption * self.light_path_distance * 100.0
            )

            # 在当前波长处应用比尔-朗伯定律。
            out: float = self.light_in.get_intensity(wave_length) * math.exp(
                -LN10 * concentration_absorption
            )

            # 保存透射光强。
            self.light_out.set_intensity_by_wave_length(wave_length, out)
