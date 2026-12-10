""" """

import math
from bisect import bisect_left


class Gas:
    """表示一种气体及其光谱吸收特性。

    Attributes:
        name (str): 气体名称。
        concentration (float): 气体浓度。
        epsilon (dict[float, float]): 波长与摩尔吸光系数的映射关系。
        wavelengths (list[float]): 按升序排列的波长列表。
    """

    def __init__(self, name: str, concentration: float):
        """初始化气体对象。

        Args:
            name: 气体名称。
            concentration: 气体浓度。
        """
        self.name = name
        self.concentration = concentration
        self.epsilon = {}
        self.wavelengths = []

    def get_epsilon(self, wave_length: float) -> float:
        """获取指定波长对应的摩尔吸光系数，支持线性插值。

        使用二分查找确定目标波长的位置。
        如果目标波长不存在，则使用相邻两个波长进行线性插值。

        如果目标波长超出已有数据范围，则返回 -1。

        Args:
            wave_length: 目标波长。

        Returns:
            float: 对应的摩尔吸光系数，无法获取时返回 -1。

        Example:
            >>> domain = Gas("CO2", 0.5)
            >>> domain.set_epsilon(400, 1.0)
            True
            >>> domain.set_epsilon(500, 2.0)
            True
            >>> domain.set_epsilon(600, 4.0)
            True
            >>> domain.get_epsilon(450)
            1.5
            >>> domain.get_epsilon(500)
            2.0
            >>> domain.get_epsilon(650)
            -1
        """
        if not self.wavelengths:
            return -1

        # 二分查找目标波长的位置。
        index = bisect_left(self.wavelengths, wave_length)

        # 精确匹配。
        if index < len(self.wavelengths) and self.wavelengths[index] == wave_length:
            return self.epsilon[wave_length]

        # 超出已有波长范围，不进行外推。
        if index == 0 or index == len(self.wavelengths):
            return -1

        # 获取相邻两个波长及其对应的吸光系数。
        x1 = self.wavelengths[index - 1]
        x2 = self.wavelengths[index]

        y1 = self.epsilon[x1]
        y2 = self.epsilon[x2]

        # 使用线性插值计算目标波长对应的吸光系数。
        return y1 + (y2 - y1) * ((wave_length - x1) / (x2 - x1))

    def set_epsilon(self, wave_length: float, epsilon: float) -> bool:
        """设置指定波长对应的摩尔吸光系数。

        如果波长已存在，则更新对应系数；否则按照升序插入新波长。

        Args:
            wave_length: 目标波长。
            epsilon: 摩尔吸光系数。

        Returns:
            bool: 设置成功返回 True。

        Example:
            >>> domain = Gas("CO2", 0.5)
            >>> domain.set_epsilon(500, 2.0)
            True
            >>> domain.set_epsilon(400, 1.0)
            True
            >>> domain.set_epsilon(500, 3.0)
            True
            >>> domain.epsilon[500]
            3.0
            >>> domain.wavelengths
            [400, 500]
        """
        # 二分查找插入位置。
        index = bisect_left(self.wavelengths, wave_length)

        # 新波长，插入有序列表。
        if index == len(self.wavelengths) or self.wavelengths[index] != wave_length:
            self.wavelengths.insert(index, wave_length)

        # 新增或更新吸光系数。
        self.epsilon[wave_length] = epsilon

        return True


class Light:
    """表示不同波长下的光强分布。

    Attributes:
        min_wave_length (int): 最小波长。
        max_wave_length (int): 最大波长。
        step (float): 波长间隔。
        is_flat (bool): 光强分布是否为平坦分布。
        intensity (dict[float, float]): 波长与光强的映射关系。
        wavelengths (list[float]): 按升序排列的波长列表。
    """

    def __init__(
        self,
        min_wave_length: int,
        max_wave_length: int,
        step: float,
        is_flat: bool = False,
    ):
        """初始化光源对象。

        Args:
            min_wave_length: 最小波长。
            max_wave_length: 最大波长。
            step: 波长间隔，必须大于 0。
            is_flat: 光强分布是否为平坦分布。

        Raises:
            ValueError: 步长不合法或最小波长大于最大波长。
        """
        if step <= 0:
            raise ValueError("step 必须大于 0")

        if min_wave_length > max_wave_length:
            raise ValueError("最小波长不能大于最大波长")

        self.min_wave_length = min_wave_length
        self.max_wave_length = max_wave_length
        self.step = step
        self.is_flat = is_flat
        self.intensity = {}
        self.wavelengths = []

    def init_flat_intensity(self, flat_intensity: float):
        """初始化平坦光强分布。

        将指定波长范围内的所有波长设置为相同光强。

        Args:
            flat_intensity: 需要设置的统一光强。

        Example:
            >>> light = Light(400, 700, 10, True)
            >>> light.init_flat_intensity(1.0)
            >>> light.intensity[400]
            1.0
        """
        self.intensity.clear()
        self.wavelengths.clear()

        count = int((self.max_wave_length - self.min_wave_length) / self.step)

        for index in range(count + 1):
            wave_length = self.min_wave_length + index * self.step
            self.intensity[wave_length] = flat_intensity
            self.wavelengths.append(wave_length)

        self.is_flat = True

    def set_intensity_by_wave_length(
        self, wave_length: float, intensity: float
    ) -> bool:
        """设置指定波长对应的光强。

        如果波长已存在，则更新对应光强；否则新增波长及光强。

        Args:
            wave_length: 目标波长。
            intensity: 需要设置的光强。

        Returns:
            bool: 设置成功返回 True。

        Example:
            >>> light = Light(400, 700, 10, False)
            >>> light.set_intensity_by_wave_length(450, 1.5)
            True
            >>> light.set_intensity_by_wave_length(450, 2.0)
            True
            >>> light.intensity[450]
            2.0
        """
        if wave_length not in self.intensity:
            index = bisect_left(self.wavelengths, wave_length)
            self.wavelengths.insert(index, wave_length)

        self.intensity[wave_length] = intensity
        return True

    def get_intensity(self, wave_length: float) -> float:
        """获取指定波长的光强，支持二分查找和线性插值。

        首先通过二分查找定位目标波长。
        如果目标波长不存在，则使用相邻的两个波长进行线性插值。

        如果目标波长超出已有数据范围，或者无法进行插值，则返回 -1。

        Args:
            wave_length: 需要查询的目标波长。

        Returns:
            float: 对应波长的光强，无法获取时返回 -1。
        """
        if not self.wavelengths:
            return -1

        # 二分查找目标波长的位置。
        index = bisect_left(self.wavelengths, wave_length)

        # 精确匹配。
        if index < len(self.wavelengths) and self.wavelengths[index] == wave_length:
            return self.intensity[wave_length]

        # 超出已有波长范围，不进行外推。
        if index == 0 or index == len(self.wavelengths):
            return -1

        # 获取相邻的两个波长。
        x1 = self.wavelengths[index - 1]
        x2 = self.wavelengths[index]

        y1 = self.intensity[x1]
        y2 = self.intensity[x2]

        # 使用线性插值计算目标波长对应的光强。
        return y1 + (y2 - y1) * ((wave_length - x1) / (x2 - x1))


class GasAbsorptionCell:
    """气体吸收池，用于模拟光经过多种气体介质后的光强变化。

    根据 Beer-Lambert 定律，计算多种气体共同作用下，
    入射光经过气体吸收后的出射光谱。

    Attributes:
        light_in (Light): 入射光对象。
        gas_list (list[Gas]): 吸收池中的气体列表。
        light_path_distance (float): 光在气体中的传播距离。
        light_out (Light): 经过气体吸收后的出射光对象。
    """

    def __init__(
        self, light_in: Light, gas_list: list[Gas], light_path_distance: float
    ):
        """初始化气体吸收池。

        Args:
            light_in (Light): 入射光对象。
            gas_list (list[Gas]): 参与光吸收的气体列表。
            light_path_distance (float): 光在气体中的传播距离。
        """
        self.light_in: Light = light_in
        self.gas_list: list[Gas] = gas_list
        self.light_path_distance: float = light_path_distance

        # 初始化出射光，其波长范围与入射光保持一致。
        self.light_out = Light(
            self.light_in.min_wave_length,
            self.light_in.max_wave_length,
            self.light_in.step,
        )

    def forward(self):
        """计算多种气体共同吸收后的出射光谱。

        使用 Beer-Lambert 定律计算各波长的透射光强：

            I(λ) = I0(λ) * exp(-L * Σ(εi(λ) * Ci))

        其中：
            I(λ): 波长 λ 对应的透射光强。
            I0(λ): 波长 λ 对应的入射光强。
            L: 光在气体中的传播距离。
            εi(λ): 第 i 种气体对波长 λ 的吸收系数。
            Ci: 第 i 种气体的浓度。

        所有气体的吸收作用通过指数项累积，
        最后统一计算透射光强，而不是分别计算后累加。

        Returns:
            None: 计算结果保存在 self.light_out 中。

        Example:
            >>> light = Light(400, 800)
            >>> gas1 = Gas(...)
            >>> gas2 = Gas(...)
            >>> cell = GasAbsorptionCell(
            ...     light_in=light,
            ...     gas_list=[gas1, gas2],
            ...     light_path_distance=10.0
            ... )
            >>> cell.forward()
            >>> intensity = cell.light_out.get_intensity(500)
        """
        # 遍历入射光的所有波长。
        for wave_length in range(
            self.light_in.min_wave_length, self.light_in.max_wave_length + 1
        ):
            # 累加所有气体在当前波长下的吸收贡献。
            total_absorption = 0
            for gas in self.gas_list:
                total_absorption += gas.get_epsilon(wave_length) * gas.concentration

            # 根据 Beer-Lambert 定律计算当前波长的透射光强。
            out = self.light_in.get_intensity(wave_length) * math.e ** (
                -self.light_path_distance * total_absorption
            )

            # 设置出射光对应波长的光强。
            self.light_out.set_intensity_by_wave_length(wave_length, out)
