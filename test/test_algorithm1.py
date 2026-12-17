from pathlib import Path

from domain.dataset import HitranGasDataset
from domain.factory import create_random_light
from domain.sensor import TCS3448
from experiment.algorithm1 import GasConcentrationAlgorithm
from experiment.eval import EvaluationMachine


BASE_DIR = Path(__file__).resolve().parents[1]
HITRAN_DIR = BASE_DIR / "data" / "hitran_gas_data" / "10000_27000"


def test_algorithm1():
    """测试 GasConcentrationAlgorithm 的评估流程。"""
    fake_light_in = create_random_light(400, 1000, 1, (0.5, 0.9))
    gas_names = ["CO2", "NO", "CO", "CH4", "H2S"]
    real_dataset = HitranGasDataset(
        str(HITRAN_DIR),
        gas_names,
        10000.0,
        27000.0,
        1,
    )
    real_dataset.load_from_dir(str(HITRAN_DIR))

    tcs3448 = TCS3448()
    algorithm = GasConcentrationAlgorithm(
        [real_dataset.get_gas(i) for i in real_dataset.gas_names],
        tcs3448,
        fake_light_in,
        1.0,
        0,
        1,
    )
    eval_machine = EvaluationMachine(
        algorithm,
        real_dataset,
        tcs3448,
        fake_light_in,
    )
    loss = eval_machine.eval()
    assert loss >= 0
    print(f"algorithm1 loss: {loss}")


if __name__ == "__main__":
    test_algorithm1()
