import numpy as np

from .interfaces import Interface
from .....base import Model, Quantities as Q
from .....utils import Units as U


class SowingV1(Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.interface_module = Interface.__module__

    @Model.is_quantity(Q.OBS, U.kg_ha)
    def sowing_amount(self) -> np.ndarray:
        """
        :return: sowing amount in [kg/ha]
        :rtype: numpy.ndarray
        """
