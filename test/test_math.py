import numpy as np

from domain.factory import create_random_light
from domain.sensor import TCS3448
from utils.math import least_squares
from utils.spectral_recontruction import *
from utils.visualize import plot_multiple


def test_least_squares():
    X = np.array([[1, 2]])
    Y = np.array([5])
    solution = least_squares(X, Y)
    assert solution == (1, 2)


def test_get_response_matrix():
    tcs3448 = TCS3448()
    fake_light_in = create_random_light(100, 900, 1, (0.5, 0.9))
    tcs3448.input(fake_light_in)
    tcs3448.output()
    print(tcs3448.sensor_output)
    predict_light_out = calculate_real_light(
        tcs3448, tcs3448.sensor_output, 100, 900, 1, 0.5, 0.9
    )
    plot_multiple(
        [fake_light_in, predict_light_out],
        "/home/hhy/hhy-data/Python/Gas/data/visualize/test_math.png",
        kind="light",
    )


test_get_response_matrix()
