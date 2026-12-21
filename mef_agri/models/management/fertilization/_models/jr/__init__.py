import numpy as np

from .....base import Model, Quantities as Q
from .....utils import Units as U
from .....tree import SearchConstraint as SC
from .....requ import SearchNodeDef, Requirement
from .....soil.base import SoilModel


class NMinFertilizationV1(Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._frs:np.ndarray = None
        from .interfaces import Interface
        self.interface_module = Interface.__module__

    @Model.is_quantity(Q.OBS, U.kg_ha)
    def NO3_applied(self) -> np.ndarray:
        r"""
        :return: applied amount of :math:`NO_{3}\ [\frac{kg}{ha}]`
        :rtype: numpy.ndarray
        """

    @Model.is_quantity(Q.OBS, U.kg_ha)
    def NH4_applied(self) -> np.ndarray:
        r"""
        :return: applied amount of :math:`NH_{4}\ [\frac{kg}{ha}]`
        :rtype: numpy.ndarray
        """

    @Model.is_required(
        'NO3', U.kg_ha, model_hints=['soil', 'layer', 'nutrients'],
        unique=True, search_constraint=SC.Constraints.DOWNSTREAM_,
        search_node_def=SearchNodeDef.in_group(
            SoilModel.LAYER_GROUP, 0, parent_hints=['zone', 'soil']
        )
    )
    def NO3_layer1(self) -> Requirement:
        """
        :return: NO3 amount of first soil layer
        :rtype: Requirement
        """

    @Model.is_required(
        'NH4', U.kg_ha, model_hints=['soil', 'layer', 'nutrients'],
        unique=True, search_constraint=SC.Constraints.DOWNSTREAM_,
        search_node_def=SearchNodeDef.in_group(
            SoilModel.LAYER_GROUP, 0, parent_hints=['zone', 'soil']
        )
    )
    def NH4_layer1(self) -> Requirement:
        """
        :return: NH4 amount of first soil layer
        :rtype: Requirement
        """

    def initialize(self, epoch=None):
        super().initialize(epoch)
        soil = self.model_tree.get_model('zone.soil')
        if soil is None:
            return

    def update(self, epoch=None):
        super().update(epoch)
        
        add_no3 = False if self.NO3_applied is None else True
        add_nh4 = False if self.NH4_applied is None else True
        if not add_no3 and not add_nh4:
            return

        self.NO3_layer1.value = self.NO3_layer1.value + self.NO3_applied
        self.NH4_layer1.value = self.NH4_layer1.value + self.NH4_applied

        self.NO3_applied = None
        self.NH4_applied = None