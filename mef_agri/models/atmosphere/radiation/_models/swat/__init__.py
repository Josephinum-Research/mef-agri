import numpy as np

from .....base import Model, Quantities as Q
from .....utils import Units as U
from .....requ import Requirement
from ...utils import *


class Radiation_V2009(Model):
    r"""
    Model to compute radiation-related quantities.

    kwargs :math:`\rightarrow` :class:`mef_agri.models.base.Model`

    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._lat:float = None

    @Model.is_quantity(Q.DOUT, U.none)
    def eccentricity_correction(self) -> float:
        r"""
        MQ - Deterministic Output

        :math:`a_{\textrm{ecorr},k}\ [\ ]` - [R1]_ (equ. 1:1.1.1)

        :return: eccentricity correction due to elliptic orbit of earth
        :rtype: float
        """

    @Model.is_quantity(Q.DOUT, U.MJ_m2xday)
    def extraterrestrial_radiation(self) -> float:
        r"""
        MQ - Deterministic Output

        :math:`a_{\textrm{exrad},k}\ [\frac{MJ}{m^2\cdot day}]` - [R1]_ (equ. 1:1.2.5)

        :return: extraterrestrial radiation (i.e. before atmosphere influence)
        :rtype: float
        """

    @Model.is_quantity(Q.ROUT, U.MJ_m2xday)
    def net_shortwave_radiation(self) -> np.ndarray:
        r"""
        MQ - Random Output

        :math:`a_{\textrm{nsrad},k}\ [\frac{MJ}{m^2\cdot day}]` - [R1]_ (equ. 1:1.2.12)

        :return: net shortwave radiation is a fraction of the observed daily incoming radiation 
        :rtype: numpy.ndarray
        """

    @Model.is_quantity(Q.ROUT, U.MJ_m2xday)
    def net_longwave_radiation(self) -> np.ndarray:
        r"""
        MQ - Random Output

        :math:`a_{\textrm{nlrad},k}\ [\frac{MJ}{m^2\cdot day}]` - [R1]_ (equ. 1:1.2.18)

        :return: net longwave radiation 
        :rtype: numpy.ndarray
        """

    @Model.is_quantity(Q.ROUT, U.MJ_m2xday)
    def net_radiation(self) -> np.ndarray:
        r"""
        MQ - Random Output

        :math:`a_{\textrm{nrad},k}\ [\frac{MJ}{m^2\cdot day}]` - [R1]_ (equ. 1:1.2.11)

        :return: daily net radiation 
        :rtype: numpy.ndarray
        """

    @Model.is_required(
        'radiation_sum', U.MJ_m2xday, model_hints='weather', unique=True
    )
    def radiation(self) -> Requirement:
        r"""
        required quantity

        :math:`a_{\textrm{rad},k}\ [\frac{MJ}{m^2\cdot day}]`

        :return: observed daily incoming radiation 
        :rtype: Requirement
        """

    @Model.is_required(
        'vapor_pressure', U.kPa, model_hints='weather', unique=True
    )
    def vapor_pressure(self) -> Requirement:
        r"""
        required quantity

        :math:`a_{\textrm{vpr},k}\ [kPa]`

        :return: current vapor pressure
        :rtype: Requirement
        """

    @Model.is_required(
        'temperature_mean', U.degK, model_hints='weather', unique=True
    )
    def temperature(self) -> Requirement:
        r"""
        required quantity

        :math:`a_{\textrm{temp},k}\ [^\circ K]`

        :return: mean air temperature 
        :rtype: Requirement
        """

    @Model.is_required(
        'daylength', U.h, model_hints='daylength', unique=True
    )
    def daylength(self) -> Requirement:
        r"""
        required quantity

        :math:`a_{\textrm{dl},k}`

        :return: daylength 
        :rtype: Requirement
        """

    @Model.is_required(
        'solar_declination', U.rad, model_hints='daylength', unique=True
    )
    def solar_declination(self) -> Requirement:
        r"""
        required quantity

        :math:`a_{\textrm{sd},k}\ [rad]`

        :return: solar declination 
        :rtype: Requirement
        """

    @Model.is_required(
        'albedo', U.frac, model_hints=['soil', 'surface'], unique=True
    )
    def albedo(self) -> Requirement:
        r"""
        required quantity

        :math:`s_{\textrm{alb},s,k}\ [\ ]`

        :return: albedo at current day (considering crops)
        :rtype: Requirement
        """

    def initialize(self, epoch):
        """
        Get the site latitude.

        :param epoch: initialzation epoch
        :type epoch: datetime.date
        """
        super().initialize(epoch)
        self._lat = self.model_tree.get_model('zone').latitude

    def update(self, epoch):
        """
        The following computations are performed

        * :func:`Radiation_V2009.eccentricity_correction`
        * :func:`Radiation_V2009.extraterrestrial_radiation`
        * :func:`net_shortwave_radiation`
        * cloud cover adjustment factor - [R1]_ (equ. 1:1.2.19)
        * net emittance - [R1]_ (equ. 1:1.2.20)
        * :func:`net_longwave_radiation`
        * :func:`net_radiation`

        :param epoch: _description_
        :type epoch: _type_
        """
        super().update(epoch)
        doy = epoch.timetuple().tm_yday

        # computation of the extraterrestrial radiation
        self.eccentricity_correction = eccentricity_correction(doy)
        self.extraterrestrial_radiation = extraterrestrial_radiation(
            self.eccentricity_correction, self.daylength.value, 
            self.solar_declination.value, self._lat
        )
        
        # net short wave radiation
        self.net_shortwave_radiation = self.radiation.value * (
            1. - self.albedo.value)
        cca = CC_A * (self.radiation.value / self.extraterrestrial_radiation)
        cca -= CC_B  # cloud cover adjustment factor ([1] equ. 1:1.2.19)
        nem = -(EM_A + EM_B * np.sqrt(self.vapor_pressure.value))  # net emittance ([1] equ. 1:1.2.20)
        self.net_longwave_radiation = (cca * nem * BOLTZMANN_CONSTANT * 
                                       np.power(self.temperature.value, 4.0))
        self.net_radiation = (self.net_shortwave_radiation + 
                              self.net_longwave_radiation)
