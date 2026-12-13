import numpy as np

from .....base import Model, Quantities as Q
from .....utils import Units as U
from .....requ import Requirement


class Roots(Model):
    r"""
    Model which computes root growth and biomass according to [R2]_ .

    kwargs :math:`\rightarrow` :class:`mef_agri.models.base.Model`
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        from .defaults import default_parameters
        self.defaults_module = default_parameters.__module__

    @Model.is_quantity(Q.STATE, U.t_ha)
    def biomass(self) -> np.ndarray:
        r"""
        MQ - State

        :math:`c_{\textrm{R-bm},k}\ [\frac{t}{ha}]`

        :return: root biomass 
        :rtype: numpy.ndarray
        """

    @Model.is_quantity(Q.ROUT, U.m)
    def depth(self) -> np.ndarray:
        r"""
        MQ - Random Output

        :math:`c_{\textrm{R-d},k}\ [m]` - [R2]_ (equ. 14)

        :return: current rooting depth 
        :rtype: numpy.ndarray
        """

    @Model.is_quantity(Q.ROUT, U.t_haxday)
    def biomass_rate(self) -> np.ndarray:
        r"""
        MQ - Random Output

        :math:`c_{\textrm{R-}\Delta\textrm{bm},k}\ [\frac{t}{ha\cdot day}]` - [R2]_ (equ. 12)

        :return: daily increase of root biomass 
        :rtype: numpy.ndarray
        """

    @Model.is_quantity(Q.PARAM, U.m)
    def depth_max(self) -> np.ndarray:
        r"""
        MQ - Parameter

        :math:`c_{\textrm{R-dm},0}\ [m]` - [R2]_ (equ. 14, table 2)

        :return: max. attainable rooting depth of crop 
        :rtype: numpy.ndarray
        """

    @Model.is_required(
        'biomass_rate', U.t_haxday, model_hints=['crop'], 
        unique=True, in_tree=True
    )
    def bmtr(self) -> Requirement:
        r"""
        required quantity

        :math:`c_{\Delta\textrm{bm},k}\ [\frac{t}{ha\cdot day}]`

        :return: increase of total biomass
        :rtype: Requirement
        """

    @Model.is_required(
        'biomass', U.t_ha, model_hints=['crop'], unique=True, in_tree=True
    )
    def bmt(self) -> Requirement:
        r"""
        required quantity

        :math:`c_{\textrm{bm},k}\ [\frac{t}{ha}]`

        :return: total dry biomass (aboveground + roots) 
        :rtype: Requirement
        """

    @Model.is_required(
        'heat_unit_index', U.none, model_hints=['development'], 
        unique=True, in_tree=True
    )
    def hui(self) -> Requirement:
        r"""
        required quantity

        :math:`c_{\textrm{D-hui},k}\ [\ ]`

        :return: current heat unit index 
        :rtype: Requirement
        """

    @Model.is_required(
        'rooting_depth_max', U.m, model_hints=['soil'], 
        unique=True, in_tree=False
    )
    def rdmax(self) -> Requirement:
        r"""
        RQ - ``'rooting_depth_max'`` from model with id ``'zone.soil'``

        :math:`s_{\textrm{rdm},0}\ [m]`

        :return: max. possible rooting depth in soil 
        :rtype: Requirement
        """

    def initialize(self, epoch):
        """
        Initialize :func:`biomass_rate` and :func:`depth` with zero vectors and 
        ensure, that initial root biomass :func:`biomass` does not exceed the 
        total crop biomass :func:`ssc_csm.models.crop.model_epic.Crop.biomass`.

        :param epoch: initialization epoch
        :type epoch: datetime.date
        """
        super().initialize(epoch)
        zv = np.zeros((self.model_tree.n_particles,))
        self.biomass_rate = zv.copy()
        self.depth = zv.copy()
        self.biomass = np.where(
            self.biomass <= self.bmt.value, self.biomass, self.bmt.value
        )

    def update(self, epoch):
        """
        The following computations are performed

        * :func:`biomass_rate`
        * :func:`biomass`
        * :func:`depth`

        :param epoch: current evaluation epoch
        :type epoch: datetime.date
        """
        super().update(epoch)

        self.biomass_rate = self.bmtr.value * (0.4 - 0.2 * self.hui.value)
        self.biomass += self.biomass_rate
        self.depth = 2.5 * self.depth_max * self.hui.value
        self.depth = np.where(
            self.depth <= self.rdmax.value, self.depth, self.rdmax.value
        )

    @Model.is_condition
    def cond_biomass(self) -> None:
        self.biomass = np.where(self.biomass >= 0., self.biomass, 0.0)
