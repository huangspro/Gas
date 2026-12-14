from domain.dataset import HitranGasDataset
from domain.factory import *
from experiment.eval import EvaluationMachine
from utils.visualize import plot_multiple, plot_light


def test_evaluation():
    fake_light_in = create_random_light()
    tcs3448 = TCS3448()
    fake_algorithm = create_fake_algorithm()
    real_dataset = HitranGasDataset(
        "/home/hhy/hhy-data/Python/Gas/data/hitran_gas_data",
        ["NO2", "NO", "CO2", "CO", "CH4", "H2S", "H2CO"],
        500.0,
        4000.0,
        1,
    )
    real_dataset.load_from_dir("/home/hhy/hhy-data/Python/Gas/data/hitran_gas_data")
    print(len(real_dataset))
    plot_multiple(
        [real_dataset.get_gas(i) for i in real_dataset.gas_names],
        "/home/hhy/hhy-data/Python/Gas/data/visualize/all_gas.png",
    )
    plot_light(
        fake_light_in, "/home/hhy/hhy-data/Python/Gas/data/visualize/fake_light_in.png"
    )
    eval_machine = EvaluationMachine(
        fake_algorithm, real_dataset, tcs3448, fake_light_in
    )
    print(eval_machine.eval())


test_evaluation()
