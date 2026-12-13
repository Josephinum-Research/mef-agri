from ..base import Model
from .daylength.model_swat import Daylength_V2009
from .radiation.model_swat import Radiation_V2009
from .weather.model_swat import Weather_V2009


class Atmosphere_V2009(Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    
