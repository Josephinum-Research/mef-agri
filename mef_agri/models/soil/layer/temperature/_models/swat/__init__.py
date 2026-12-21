import numpy as np

from ......base import Model, Quantities as Q
from ......utils import Units as U
from ......requ import Requirement
from ......tree import SearchConstraint as SC


class Temperature_V2009(Model):
    LAG_COEFF = 0.8

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @Model.is_quantity(Q.STATE, U.degC)
    def temperature(self) -> np.ndarray:
        r"""
        MQ - State

        :math:`s_{\textrm{T-t},i,k}\ [^\circ C]`

        :return: soil layer temperature 
        :rtype: numpy.ndarray
        """

    @Model.is_required(
        'damping_depth', U.mm, model_hints=['zone', 'soil'],
        unique=True, in_tree=True
    )
    def damping_depth(self) -> Requirement:
        r"""
        RQ

        :math:`s_{\textrm{T-dd},k}\ [mm]`

        :return: current damping depth of the soil 
        :rtype: Requirement
        """

    @Model.is_required(
        'center_depth', U.mm, model_hints=['soil', 'layer'],
        search_constraint=SC.Constraints.NEAREST_UP_,
        unique=True, in_tree=True
    )
    def layer_depth_center(self) -> Requirement:
        r"""
        RQ

        :math:`s_{\textrm{lcd},i,0}\ [mm]`

        :return: depth of layer center
        :rtype: Requirement
        """

    @Model.is_required(
        'temperature_mean_annual', U.degC, 
        model_hints=['atmosphere', 'weather'], unique=True
    )
    def temp_annual(self) -> Requirement:
        r"""
        RQ

        :math:`a_{\bar{\textrm{t}}}\ [^\circ C]`

        :return: mean annual temperature
        :rtype: Requirement
        """

    @Model.is_required(
        'temperature', U.degC, model_hints=['soil', 'surface', 'temperature'],
        unique=True, in_tree=True
    )
    def temp_surf(self) -> Requirement:
        r"""
        RQ

        :math:`s_{\textrm{T-t},s,k}\ [^\circ C]`

        :return: soil surface temperature 
        :rtype: Requirement
        """

    def initialize(self, epoch):
        """
        Just the super call happens in this method.

        :param epoch: initialization epoch
        :type epoch: datetime.date
        """
        super().initialize(epoch)

    def update(self, epoch):
        """
        The following computations are performed

        * computation of the depth factor - [R1]_ (equ. 1:1.3.4)
        * computation of the soil layer temperature - [R1]_ (equ. 1:1.3.3)

        :param epoch: current evaluation epoch
        :type epoch: datetime.date
        """
        super().update(epoch)

        # depth factor to compute temperature [R1]_ equ. 1:1.3.4
        aux = self.layer_depth_center.value / self.damping_depth.value
        df = aux / (aux + np.exp(-0.867 - 2.078 * aux))
        # computation of soil layer temperature [R1]_ equ. 1:1.3.3
        td = self.temp_annual.value - self.temp_surf.value
        self.temperature = self.LAG_COEFF * self.temperature + (
            1.0 - self.LAG_COEFF) * (df  * td + self.temp_surf.value)
