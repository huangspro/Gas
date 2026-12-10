from domain.factory import (
    create_random_gas_dataset,
    create_random_tcs3448,
    create_random_light,
)
from experiment.algorithm import Algorithm
from experiment.eval import EvaluationMachine


class Algo1(Algorithm):
    def __init__(self):
        super().__init__("algo1")

    def run(self) -> list[float]:
        self.al_output = [1 for i in range(len(self.al_input))]
        return self.al_output


alg1 = Algo1()
eval_machine1 = EvaluationMachine(
    alg1, create_random_gas_dataset(), create_random_tcs3448(), create_random_light()
)
print(eval_machine1.eval())
