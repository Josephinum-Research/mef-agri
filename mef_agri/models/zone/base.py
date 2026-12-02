import numpy as np

from ..base import Model
from ..crop_rotation import CropRotation


class Zone(Model):
    """
    Base class for zones.
    The zone model represents the top-level-model in a model-tree
    """
    def __init__(self, model_name:str|None=None) -> None:
        if model_name is None:
            model_name = 'zone'
        super().__init__(model_name=model_name)

        self._lat:float = None
        self._height:float = None
        self._cropr:CropRotation = CropRotation(self)

    @property
    def crop_rotation(self):
        """
        :return: crop rotation object
        :rtype: mef_agri.models.crop_rotation.CropRotation
        """
        return self._cropr
    
    @property
    def latitude(self) -> float:
        """
        :return: mean latitude of the zone [rad]
        :rtype: float
        """
        return self._lat
    
    @latitude.setter
    def latitude(self, value:float):
        self._lat = value
    
    @property
    def height(self) -> float:
        """
        :return: mean height/altitude of the zone [m]
        :rtype: float
        """
        return self._height
    
    @height.setter
    def height(self, value:float):
        self._height = value

    def update(self, epoch):
        super().update(epoch)
