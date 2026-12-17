from domain.dataset import HitranGasDataset
from domain.factory import create_random_light
from domain.sensor import TCS3448
from experiment.algorithm1 import GasConcentrationAlgorithm
from experiment.eval import EvaluationMachine


def test_algorithm1():

    fake_light_in = create_random_light(100, 900, 1, (0.5, 0.9))
    real_dataset = HitranGasDataset(
        "/home/hhy/hhy-data/Python/Gas/data/hitran_gas_data",
        ["CO2", "NO", "CO", "CH4", "H2S"],
        10000.0,
        27000.0,
        1,
    )

    tcs3448 = TCS3448()
    real_dataset.load_from_dir("/home/hhy/hhy-data/Python/Gas/data/hitran_gas_data")
    algorithm = GasConcentrationAlgorithm(
        [real_dataset.get_gas(i) for i in real_dataset.gas_names],
        tcs3448,
        fake_light_in,
        1.0,
        0,
        1,
    )
    EVM = EvaluationMachine(algorithm, real_dataset, tcs3448, fake_light_in)
    print(EVM.eval())


test_algorithm1()
