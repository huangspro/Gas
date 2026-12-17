"""光谱气体分析算法的评估机器。"""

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
    """通过模拟气体吸收评估光谱算法。

    评估流程包括气体组合生成、光谱吸收模拟、传感器采集、算法推理和损失计算。

    Attributes:
        dataset: 包含实验气体的气体数据集。
        algorithm: 待评估的算法。
        sensor: 用于采集透射光谱的传感器。
        light_in: 入射光源。
        kwargs: 可选的实验配置参数。
    """

    def __init__(
        self,
        algorithm: Algorithm,
        dataset: GasDataset,
        sensor: Sensor,
        light_in: Light,
        **kwargs: object,
    ) -> None:
        """初始化评估机器。

        Args:
            algorithm: 待评估的算法实例。
            dataset: 包含实验气体的数据集。
            sensor: 光谱传感器实例。
            light_in: 入射光源。
            **kwargs: 可选的实验配置参数。

        Example:
            machine = EvaluationMachine(
                algorithm,
                dataset,
                sensor,
                light,
            )
        """
        self.dataset: GasDataset = dataset
        self.algorithm: Algorithm = algorithm
        self.sensor: Sensor = sensor
        self.light_in: Light = light_in
        self.kwargs: dict[str, object] = kwargs

    def eval(self) -> float:
        """运行吸收模拟并评估算法性能。

        针对每种气体数量随机生成气体组合。被选中的气体浓度在
        [0.5, 1.0] mol/L 内随机取值，未被选中的气体浓度设为 0。

        Returns:
            float: 累积的预测平方误差。

        Example:
            loss = EvaluationMachine(
                algorithm,
                dataset,
                sensor,
                light,
            ).eval()
        """
        # 获取数据集中的所有气体。
        all_gases: list[Gas] = list(self.dataset.data.values())

        # 为每种选中的气体数量保存一个气体组合。
        gas_dict: dict[int, list[Gas]] = {}

        # 构建气体数量从 1 到数据集大小的所有组合。
        for num_of_gas in range(1, len(all_gases) + 1):
            # 不放回地随机抽取气体。
            selected_gases = random.sample(
                all_gases,
                num_of_gas,
            )

            # 记录被选中的气体名称，用于分配浓度。
            selected_names = {gas.name for gas in selected_gases}

            # 构建完整的气体组合。
            gas_combination: list[Gas] = []

            for gas in all_gases:
                # 深拷贝以避免修改原始数据集。
                gas_copy: Gas = copy.deepcopy(gas)

                # 为选中的气体设置随机浓度。
                if gas_copy.name in selected_names:
                    gas_copy.concentration = random.uniform(0.5, 1.0)

                # 未选中的气体浓度设为 0。
                else:
                    gas_copy.concentration = 0.0

                gas_combination.append(gas_copy)

            gas_dict[num_of_gas] = gas_combination

        # 随机选择光程长度。
        light_path_distance: float = random.uniform(1.0, 10.0)

        # 与支持光程设置的算法同步光程长度。
        set_optical_path_length = getattr(
            self.algorithm, "set_optical_path_length", None
        )
        if set_optical_path_length is not None:
            set_optical_path_length(light_path_distance)

        # 初始化累积评估损失。
        loss: float = 0.0

        # 评估每个生成的气体组合。
        for num_of_gas, gas_combination in gas_dict.items():
            # 为该组合构造吸收池。
            cell: GasAbsorptionCell = GasAbsorptionCell(
                self.light_in,
                gas_combination,
                light_path_distance,
            )

            # 模拟光吸收过程。
            cell.forward()

            # 让传感器采集透射光谱。
            self.sensor.input(cell.light_out)
            plot_multiple(
                [self.light_in, cell.light_out],
                str(VISUALIZE_DIR / f"cell_output_{num_of_gas}_gases.png"),
                labels=["original", "cell"],
                kind="light",
            )
            # 将传感器输出送入算法。
            self.algorithm.input(self.sensor.output())

            # 运行算法推理。
            self.algorithm.output()

            # 按气体名称对齐真实结果和预测结果。
            actual = {gas.name: gas.concentration for gas in gas_combination}
            predicted = {
                gas.name: self.algorithm.al_output.get(gas.name, 0.0)
                for gas in gas_combination
            }

            # 累加所有气体（包括浓度为零）的预测误差。
            loss += sum(
                (predicted[gas.name] - gas.concentration) ** 2
                for gas in gas_combination
            )

            # 绘制该组合的真实浓度与预测浓度对比图。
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
