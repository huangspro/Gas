"""光谱气体分析算法的评估机器"""

import copy
import random
from pathlib import Path

from domain.dataset import GasDataset
from domain.experiment_object import Gas, Light, GasAbsorptionCell
from domain.sensor import Sensor
from experiment.algorithm import Algorithm
from utils.visualize import plot_gas_combination, plot_multiple


VISUALIZE_DIR: Path = Path(__file__).resolve().parents[2] / "data" / "visualize"


class EvaluationMachine:
    """通过模拟气体吸收评估光谱算法

    评估流程包括气体组合生成、光谱吸收模拟、传感器采集、算法推理和损失计算

    Attributes:
        dataset: 包含实验气体的气体数据集
        algorithm: 待评估的算法
        sensor: 用于采集透射光谱的传感器
        light_in: 入射光源
        kwargs: 可选的实验配置参数
    """

    def __init__(
        self,
        algorithm: Algorithm,
        dataset: GasDataset,
        sensor: Sensor,
        light_in: Light,
        num_of_samples: int,
        **kwargs: object,
    ) -> None:
        """初始化评估机器

        Args:
            algorithm: 待评估的算法实例
            dataset: 包含实验气体的数据集
            sensor: 光谱传感器实例
            light_in: 入射光源
            **kwargs: 可选的实验配置参数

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
        self.num_of_samples: int = num_of_samples
        self.kwargs: dict[str, object] = kwargs

    def eval(self) -> float:
        """运行吸收模拟并评估算法性能

        针对每种气体数量随机生成 10 个气体组合样本
        被选中的气体浓度在 [0.5, 1.0] mol/L 内随机取值，
        未被选中的气体浓度设为 0

        Returns:
            float: 累积的预测平方误差

        Example:
            loss = EvaluationMachine(
                algorithm,
                dataset,
                sensor,
                light,
            ).eval()
        """
        # 获取数据集中的所有气体
        all_gases: list[Gas] = list(self.dataset.data.values())

        light_path_distance: float = 1.0

        # 初始化累积评估损失
        loss: float = 0.0

        # 评估气体数量从 1 到数据集大小的所有组合
        for num_of_gas in range(1, len(all_gases) + 1):
            for sample_index in range(self.num_of_samples):
                # 不放回地随机抽取气体
                selected_gases: list[Gas] = random.sample(
                    all_gases,
                    num_of_gas,
                )

                # 记录被选中的气体名称，用于分配浓度
                selected_names: set[str] = {gas.name for gas in selected_gases}

                # 构建完整的气体组合
                gas_combination: list[Gas] = []

                for gas in all_gases:
                    # 深拷贝以避免修改原始数据集
                    gas_copy: Gas = copy.deepcopy(gas)

                    # 为选中的气体设置随机浓度
                    if gas_copy.name in selected_names:
                        gas_copy.concentration = random.uniform(0.5, 1.0)

                    # 未选中的气体浓度设为 0
                    else:
                        gas_copy.concentration = 0.0

                    gas_combination.append(gas_copy)

                # 构造吸收池
                cell: GasAbsorptionCell = GasAbsorptionCell(
                    self.light_in,
                    gas_combination,
                    light_path_distance,
                )
                cell.forward()
                self.sensor.input(cell.light_out)

                # 每种气体数量的第一个样本进行光谱可视化
                if sample_index == 0:
                    plot_multiple(
                        [self.light_in, cell.light_out],
                        str(VISUALIZE_DIR / f"cell_output_{num_of_gas}_gases.png"),
                        labels=["original", "cell"],
                        kind="light",
                    )
                self.algorithm.input(self.sensor.output())
                self.algorithm.output()

                # 按气体名称对齐真实结果和预测结果
                actual: dict[str, float] = {
                    gas.name: gas.concentration for gas in gas_combination
                }
                predicted: dict[str, float] = {
                    gas.name: self.algorithm.al_output.get(gas.name, 0.0)
                    for gas in gas_combination
                }

                # 累加所有气体（包括浓度为零）的预测误差
                loss += sum(
                    (predicted[gas.name] - gas.concentration) ** 2
                    for gas in gas_combination
                )

                # 只对每种气体数量的第一个样本绘制浓度对比图
                if sample_index == 0:
                    plot_gas_combination(
                        [actual, predicted],
                        labels=[
                            "Actual",
                            self.algorithm.name,
                        ],
                        save_path=str(
                            VISUALIZE_DIR / f"gas_comparison_{num_of_gas}_gases.png"
                        ),
                    )

        print(
            f"all test finished, the loss of {self.algorithm.name} = {loss / (self.num_of_samples * len(all_gases))}"
        )

        return loss / (self.num_of_samples * len(all_gases))
