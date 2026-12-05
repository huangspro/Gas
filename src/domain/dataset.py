class GasDataset:
    def __init__(self):
        """初始化气体数据集。

        Attributes:
            data: 气体数据字典，键为气体名称，值为对应的吸收系数列表。
        """
        self.data: dict[str, list[float]] = {}

    def get_epsilon_from_range(
        self, gas_name: str, mini: float, maxi: float
    ) -> float | None:
        """计算指定气体在给定数值范围内的吸收系数之和。

        Args:
            gas_name: 气体名称。
            mini: 数据筛选范围的最小值，包含边界。
            maxi: 数据筛选范围的最大值，包含边界。

        Returns:
            float | None: 范围内吸收系数之和；气体不存在时返回 None。

        Examples:
            >>> dataset = GasDataset()
            >>> dataset.data["CO2"] = [1.0, 2.0, 3.0, 4.0]
            >>> dataset.get_epsilon_from_range("CO2", 2.0, 3.0)
            5.0
        """
        if gas_name not in self.data:
            return None

        gas = self.data[gas_name]
        result = 0.0

        for value in gas:
            if mini <= value <= maxi:
                result += value

        return result

    def get_absorption_by_concentration(
        self,
        concentration: float,
        gas_name: str,
        mini: float,
        maxi: float,
        optical_dis: float,
    ) -> float | None:
        """根据气体浓度计算指定范围内的光吸收量。

        计算公式：
            absorption = concentration * epsilon * optical_dis

        Args:
            concentration: 气体浓度。
            gas_name: 气体名称。
            mini: 吸收系数筛选范围的最小值，包含边界。
            maxi: 吸收系数筛选范围的最大值，包含边界。
            optical_dis: 光程长度。

        Returns:
            float | None: 计算得到的光吸收量；气体不存在时返回 None。

        Examples:
            >>> dataset = GasDataset()
            >>> dataset.data["CO2"] = [1.0, 2.0, 3.0, 4.0]
            >>> dataset.get_absorption_by_concentration(
            ...     0.5, "CO2", 2.0, 3.0, 10.0
            ... )
            25.0
        """
        if gas_name not in self.data:
            return None

        epsilon = self.get_epsilon_from_range(gas_name, mini, maxi)

        return concentration * epsilon * optical_dis
