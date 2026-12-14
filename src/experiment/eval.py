import random

from domain.dataset import GasDataset
from domain.experiment_object import *
from domain.sensor import Sensor
from experiment.algorithm import Algorithm


class EvaluationMachine:
    """光谱算法评估机。

    用于模拟不同气体组合下的光谱吸收过程，并评估光谱分析算法
    对气体组合的识别或预测能力。

    评估流程包括气体组合生成、光谱吸收模拟、传感器信号采集、
    算法推理以及预测结果与真实气体组合之间的误差计算。

    Attributes:
        dataset: 气体数据集，包含参与实验的气体信息。
        algorithm: 待评估的光谱分析算法实例。
        sensor: 用于采集出射光谱的传感器实例。
        light_in: 实验使用的入射光源实例。
        kwargs: 其他可选实验配置参数。
    """

    def __init__(
        self,
        algorithm: Algorithm,
        dataset: GasDataset,
        sensor: Sensor,
        light_in: Light,
        **kwargs: object,
    ) -> None:
        """初始化光谱算法评估机。

        Args:
            algorithm: 待评估的光谱分析算法实例。
            dataset: 实验使用的气体数据集。
            sensor: 光谱传感器实例。
            light_in: 入射光源实例。
            **kwargs: 其他可选实验配置参数。
        """
        self.dataset: GasDataset = dataset
        self.algorithm: Algorithm = algorithm
        self.sensor: Sensor = sensor
        self.light_in: Light = light_in
        self.kwargs: dict[str, object] = kwargs

    def eval(self) -> float:
        """执行光谱吸收实验并评估算法性能。

        首先随机生成不同气体数量对应的气体组合，然后构建气体
        吸收池模拟光谱吸收过程。通过传感器采集出射光谱，
        将传感器输出输入待评估算法，并计算预测结果与真实气体
        组合之间的误差。

        Returns:
            float: 实验累计误差。
        """

        # 随机生成不同气体数量对应的气体组合。
        # 字典的 key 为气体数量，value 为对应的随机气体组合。
        gas_dict: dict[int, list[Gas]] = {}

        # 遍历不同的气体数量，生成对应的随机组合。
        for num_of_gas in range(1, len(self.dataset) + 1):
            # 从数据集中无放回地随机抽取指定数量的气体。
            gas_dict[num_of_gas] = random.sample(
                list(self.dataset.data.values()),
                num_of_gas,
            )
            for i in range(len(gas_dict[num_of_gas])):
                gas_dict[num_of_gas][i].concentration = random.uniform(0.5, 1)

        # 随机设置光在气体吸收池中的传播距离，范围为 [1, 10]。
        light_path_distances: float = random.uniform(1, 10)

        # 初始化实验累计误差。
        loss: float = 0.0

        # 遍历不同气体数量对应的实验组合。
        for num_of_gas, gas_combination in gas_dict.items():
            # 根据入射光源、气体组合和光程距离构建气体吸收池。
            cell: GasAbsorptionCell = GasAbsorptionCell(
                self.light_in,
                gas_combination,
                light_path_distances,
            )
            cell.forward()
            self.sensor.input(cell.light_out)
            self.algorithm.input(self.sensor.output())
            self.algorithm.output()

            # 累加当前实验的预测误差。
            loss += sum(
                [
                    (self.algorithm.al_output[i.name] - i.concentration) ** 2
                    for i in gas_combination
                ]
            )

            # 输出当前实验的气体数量、算法预测结果和真实气体组合。
            print(
                f"algorithm {self.algorithm.name} output: {self.algorithm.al_output}\n"
                f"real combination: {[(i.name, i.concentration) for i in gas_combination]}"
            )

        print(f"all test finished, the loss of algorithm = {loss}")
        return loss
