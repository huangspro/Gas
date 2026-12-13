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

        # 随机设置光在气体吸收池中的传播距离，范围为 [1, 10]。
        light_path_distances: float = random.uniform(1, 10)

        # 初始化实验累计误差。
        score: float = 0.0

        # 遍历不同气体数量对应的实验组合。
        for num_of_gas, gas_combination in gas_dict.items():
            # 根据入射光源、气体组合和光程距离构建气体吸收池。
            cell: GasAbsorptionCell = GasAbsorptionCell(
                self.light_in,
                gas_combination,
                light_path_distances,
            )

            # 执行光谱吸收模拟，计算吸收后的出射光谱。
            cell.forward()

            # 将吸收池输出的光谱输入传感器。
            self.sensor.real_input(cell.light_out)

            # 执行传感器测量，获取各通道的输出信号。
            self.sensor.output()

            # 将传感器各通道的输出信号输入待评估算法。
            self.algorithm.algorithm_input(list(self.sensor.sensor_output.values()))

            # 执行算法推理，获取气体识别或预测结果。
            self.algorithm.run()

            # 输出当前实验的气体数量、算法预测结果和真实气体组合。
            print(
                f"algorithm {self.algorithm.name} output: "
                f"{self.algorithm.al_output}\n"
                f"real combination: {[gas.concentration for gas in gas_combination]}"
            )

            # 累加当前实验的预测误差。
            score += sum(
                (self.algorithm.al_output[i] - gas_combination[i].concentration) ** 2
                for i in range(len(gas_combination))
            )

        print(f"all test finished, the score of algorithm = {score}")

        return score
