"""GasConcentrationAlgorithm 评估流程的测试。"""
from copy import deepcopy
from pathlib import Path

from domain.dataset import HitranGasDataset
from domain.factory import create_random_light
from domain.sensor import TCS3448
from experiment.algorithm import Algorithm, CAlgorithm
from experiment.algorithm1 import GasConcentrationAlgorithm
from experiment.algorithm2 import GasConcentrationAlgorithm2
from experiment.calgorithm1 import CAlgorithm1
from experiment.eval import EvaluationMachine

BASE_DIR: Path = Path(__file__).resolve().parents[1]
HITRAN_DIR: Path = BASE_DIR / "data" / "hitran_gas_data" / "10000_27000"

# 生成 400-1000 nm 的随机入射光
fake_light_in = create_random_light(400, 1000, 1, (0.5, 0.9))
gas_names: list[str] = ["CO2", "NO", "CO", "CH4", "H2S"]
# 加载 HITRAN 气体吸收数据
real_dataset: HitranGasDataset = HitranGasDataset(
    str(HITRAN_DIR),
    gas_names,
    10000.0,
    27000.0,
    1,
)
real_dataset.load_from_dir(str(HITRAN_DIR))
tcs3448: TCS3448 = TCS3448()


def eval_algorithm(algorithm: Algorithm):
    eval_machine: EvaluationMachine = EvaluationMachine(
        algorithm, real_dataset, tcs3448, fake_light_in, 100
    )
    eval_machine.eval()


if __name__ == "__main__":
    algorithm1 = GasConcentrationAlgorithm(
        [real_dataset.get_gas(i) for i in real_dataset.gas_names],
        tcs3448,
        fake_light_in,
        1.0,
        0,
        1,
    )
    algorithm2 = GasConcentrationAlgorithm2(
        [real_dataset.get_gas(i) for i in real_dataset.gas_names],
        tcs3448,
        fake_light_in,
        1.0,
        0,
        1,
    )
    calgorithm1 = CAlgorithm1("c1", "/home/hhy/hhy-data/sketch_dec8a/tcs3448/main", tcs3448, fake_light_in)
    eval_algorithm(algorithm1)
    eval_algorithm(algorithm2)
    eval_algorithm(calgorithm1)
