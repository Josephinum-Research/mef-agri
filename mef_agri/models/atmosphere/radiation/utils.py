import numpy as np


EARTH_ROTATION_VELOCITY = 0.2618  # [rad/h]
SOLAR_CONSTANT = 4.921  # [MJ/m2/h]
BOLTZMANN_CONSTANT = 4.903e-9  # [MJ / (m^2 x K^4 x day)]
CC_A, CC_B = 1.2, -0.2  # coefficients for cloud cover adjustment (General values of table 1:1-3 in [1])
EM_A, EM_B = 0.39, -0.158  # coefficients for net emittence computation (General values of table 1:1-3 in [1])


def eccentricity_correction(doy:int) -> float:
    """
    According to [R1]_ (equ. 1:1.1.1)

    :param doy: n-th day of the year
    :type doy: int
    :return: eccentricity correction [ ]
    :rtype: float
    """
    return 1.0 + 0.033 * np.cos((2 * np.pi * doy) / 365)


def extraterrestrial_radiation(
        exc_corr:float, dayl:float, sd:float, lat:float
    ) -> float:
    r"""
    According to [R1]_ (equ. 1:1.2.5)

    :param exc_corr: eccentricity correction [ ]
    :type exc_corr: float
    :param dayl: daylength [h]
    :type dayl: float
    :param sd: solar declination [rad]
    :type sd: float
    :param lat: site latitude [rad]
    :type lat: float
    :return: extraterrestrial radiation :math:`\frac{MJ}{m^2\cdot day}`
    :rtype: float
    """
    aux = EARTH_ROTATION_VELOCITY * dayl * 0.5  # sunrise hour is half daylength
    term1 = (24 / np.pi) * SOLAR_CONSTANT * exc_corr
    term2 = aux * np.sin(sd) * np.sin(lat)
    term2 += np.cos(sd) * np.cos(lat) * np.sin(aux)
    return term1 * term2