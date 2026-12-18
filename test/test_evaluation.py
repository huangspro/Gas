"""EvaluationMachine 工作流程的测试。"""

from pathlib import Path

from domain.dataset import HitranGasDataset
from domain.factory import create_random_light, create_fake_algorithm
from domain.sensor import TCS3448
from experiment.eval import EvaluationMachine
from utils.visualize import plot_multiple, plot_light


BASE_DIR: Path = Path(__file__).resolve().parents[1]
HITRAN_DIR: Path = BASE_DIR / "data" / "hitran_gas_data" / "10000_27000"
VISUALIZE_DIR: Path = BASE_DIR / "data" / "visualize"


def test_evaluation() -> None:
    """测试评估机器的完整运行流程。

    Example:
        test_evaluation()
    """
    # 创建默认随机光源和假算法
    fake_light_in = create_random_light()
    tcs3448: TCS3448 = TCS3448()
    fake_algorithm = create_fake_algorithm()
    gas_names: list[str] = ["NO", "CO2", "CO", "CH4", "H2S"]
    # 加载 HITRAN 气体吸收数据
    real_dataset: HitranGasDataset = HitranGasDataset(
        str(HITRAN_DIR),
        gas_names,
        10000.0,
        27000.0,
        1,
    )
    real_dataset.load_from_dir(str(HITRAN_DIR))
    assert len(real_dataset) == len(gas_names)
    plot_multiple(
        [real_dataset.get_gas(i) for i in real_dataset.gas_names],
        str(VISUALIZE_DIR / "all_gas.png"),
    )
    plot_light(
        fake_light_in,
        str(VISUALIZE_DIR / "fake_light_in.png"),
    )
    # 构造评估机器并计算损失
    eval_machine: EvaluationMachine = EvaluationMachine(
        fake_algorithm, real_dataset, tcs3448, fake_light_in
    )
    loss: float = eval_machine.eval()
    assert loss >= 0


if __name__ == "__main__":
    test_evaluation()
