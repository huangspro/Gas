import random

from domain.dataset import GasDataset
from domain.experiment_object import *
from domain.sensor import TCS3448
from experiment.algorithm import Algorithm


class EvaluationMachine:
    def __init__(self, algorithm: Algorithm, dataset: GasDataset, **kwargs) -> None:
        self.dataset = dataset
        self.algorithm = algorithm
        self.kwargs = kwargs

    def eval(self):
        # build experiment environment
        light_in = Light(2, 25, 0.02, is_flat=True)
        light_in.init_flat_intensity(0.9)

        gas_list = []
        for num_of_gas in range(len(self.dataset)):
            gas_list.append(random.sample(list(self.dataset.keys()), num_of_gas))

        light_path_distances = random.uniform(1, 10)

        sensor = TCS3448()

        for gas_combination in gas_list:
            cell = GasAbsorptionCell(light_in, gas_combination, light_path_distances)
            cell.forward()
            sensor.real_input(cell.light_out)
            sensor.output()
            self.algorithm.algorithm_input(list(sensor.sensor_output.values()))
            self.algorithm.run()

            print(
                f"algorithm {self.algorithm.name} output: {self.algorithm.al_output}\nreal combination: {gas_combination}"
            )
