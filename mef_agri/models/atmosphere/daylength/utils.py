import numpy as np


EARTH_ROTATION_VELOCITY = 0.2618  # [rad/h]


def compute_solar_declination(doy:int) -> float:
    """
    :param doy: n-th day of the year
    :type doy: int
    :return: solar declination [rad]
    :rtype: float
    """
    return np.arcsin(0.4 * np.sin(((2 * np.pi) / 365.0) * (doy - 82)))


def compute_daylength(sd:float, lat:float) -> float:
    """
    :param sd: solar declination [rad]
    :type sd: float
    :param lat: geographic latitude [rad]
    :type lat: float
    :return: daylength [h]
    :rtype: float
    """
    cosarg = -np.tan(sd) * np.tan(lat)
    if np.abs(cosarg) > 1.0:
            msg = 'No sunrise/sunset at the provided site - this case is not '
            msg += 'considered yet!'
            raise ValueError(msg)
    return (2 * np.arccos(cosarg)) / EARTH_ROTATION_VELOCITY
