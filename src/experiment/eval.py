import copy
import random
from pathlib import Path

from domain.dataset import GasDataset
from domain.experiment_object import Gas, Light, GasAbsorptionCell
from domain.sensor import Sensor
from experiment.algorithm import Algorithm
from utils.visualize import plot_gas_combination, plot_multiple


VISUALIZE_DIR = Path(__file__).resolve().parents[2] / "data" / "visualize"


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

        首先随机生成不同气体数量对应的气体组合。
        每个组合均包含数据集中的全部气体，其中被选中的气体
        浓度随机设置为 [0.5, 1.0]，未被选中的气体浓度设置为 0。

        然后构建气体吸收池模拟光谱吸收过程，通过传感器采集
        出射光谱，将传感器输出输入待评估算法，并计算预测结果
        与真实气体组合之间的均方误差之和。

        Returns:
            float: 实验累计误差。
        """

        # 获取数据集中的全部气体。
        all_gases: list[Gas] = list(self.dataset.data.values())

        # 存储不同气体数量对应的实验组合。
        gas_dict: dict[int, list[Gas]] = {}

        # 遍历不同的气体数量。
        for num_of_gas in range(1, len(all_gases) + 1):
            # 无放回随机抽取指定数量的气体。
            selected_gases = random.sample(
                all_gases,
                num_of_gas,
            )

            # 记录被选中气体的名称。
            selected_names = {gas.name for gas in selected_gases}

            # 构建完整气体组合。
            gas_combination: list[Gas] = []

            for gas in all_gases:
                # 深拷贝气体对象，避免修改原始数据集。
                gas_copy: Gas = copy.deepcopy(gas)

                # 被选中的气体设置随机浓度。
                if gas_copy.name in selected_names:
                    gas_copy.concentration = random.uniform(0.5, 1.0)

                # 未被选中的气体浓度设置为 0。
                else:
                    gas_copy.concentration = 0.0

                gas_combination.append(gas_copy)

            gas_dict[num_of_gas] = gas_combination

        # 随机设置光在气体吸收池中的传播距离。
        light_path_distance: float = random.uniform(1.0, 10.0)

        # 将光程同步给支持该设置的算法。
        set_optical_path_length = getattr(
            self.algorithm, "set_optical_path_length", None
        )
        if set_optical_path_length is not None:
            set_optical_path_length(light_path_distance)

        # 初始化实验累计误差。
        loss: float = 0.0

        # 遍历不同气体数量对应的实验组合。
        for num_of_gas, gas_combination in gas_dict.items():
            # 根据入射光源、气体组合和光程距离构建气体吸收池。
            cell: GasAbsorptionCell = GasAbsorptionCell(
                self.light_in,
                gas_combination,
                light_path_distance,
            )

            # 模拟光谱吸收过程。
            cell.forward()

            # 传感器采集出射光谱。
            self.sensor.input(cell.light_out)
            plot_multiple(
                [self.light_in, cell.light_out],
                str(VISUALIZE_DIR / f"cell_output_{num_of_gas}_gases.png"),
                labels=["original", "cell"],
                kind="light",
            )
            # 将传感器输出输入待评估算法。
            self.algorithm.input(self.sensor.output())

            # 执行算法推理。
            self.algorithm.output()

            # 对齐真实气体与预测结果。
            actual = {gas.name: gas.concentration for gas in gas_combination}
            predicted = {
                gas.name: self.algorithm.al_output.get(gas.name, 0.0)
                for gas in gas_combination
            }

            # 累加当前实验中所有气体的预测误差。
            # 包括实际存在的气体和浓度为 0 的气体。
            loss += sum(
                (predicted[gas.name] - gas.concentration) ** 2
                for gas in gas_combination
            )

            # 输出当前实验的气体数量、算法预测结果和真实气体组合。
            plot_gas_combination(
                [actual, predicted],
                labels=[
                    "Actual",
                    self.algorithm.name,
                ],
                save_path=str(VISUALIZE_DIR / f"gas_comparison_{num_of_gas}_gases.png"),
            )

        print(f"all test finished, the loss of algorithm = {loss}")

        return loss
