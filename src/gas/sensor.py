import abc

from gas.experiment_object import Light


class Sensor(abc.ABC):
    def __init__(self, name:str):
        self._name = name
        self.real_input:Light = Light(0,0,0)
        self.sensor_output:list[float] = []

    def real_input(self, real_light_in):
        self.real_input = real_light_in

    @abc.abstractmethod
    def output(self) -> list[float]:
        pass