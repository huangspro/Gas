from domain.experiment_object import Gas


class GasDataset:
    def __init__(self):
        """初始化气体数据集。

        Attributes:
            data: 气体数据字典，键为气体名称，值为对应的吸收系数列表。
        """
        self.data: dict[str, Gas] = {}

    def load(self):
        pass

    def get_gas(self, gas_name: str) -> Gas:
        return self.data.get(gas_name, None)

    def __len__(self):
        return len(self.data)
