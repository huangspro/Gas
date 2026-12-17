from pathlib import Path

from domain.dataset import HitranGasDataset
from domain.factory import create_random_light, create_fake_algorithm
from domain.sensor import TCS3448
from experiment.eval import EvaluationMachine
from utils.visualize import plot_multiple, plot_light


BASE_DIR = Path(__file__).resolve().parents[1]
HITRAN_DIR = BASE_DIR / "data" / "hitran_gas_data" / "10000_27000"
VISUALIZE_DIR = BASE_DIR / "data" / "visualize"


def test_evaluation():
    fake_light_in = create_random_light()
    tcs3448 = TCS3448()
    fake_algorithm = create_fake_algorithm()
    gas_names = ["NO", "CO2", "CO", "CH4", "H2S"]
    real_dataset = HitranGasDataset(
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
    eval_machine = EvaluationMachine(
        fake_algorithm, real_dataset, tcs3448, fake_light_in
    )
    loss = eval_machine.eval()
    assert loss >= 0


if __name__ == "__main__":
    test_evaluation()
