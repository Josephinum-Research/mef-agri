from ....base import Model
from ...base import Zone as ZBase

from ....atmosphere import Atmosphere_SWAT_V2009
from ....soil import Soil_SWAT_V2009_EPIC
from ....management import ManagementV1_JR


class ZoneJR_V1(ZBase):
    """
    Variant of a zone model which can be used for model-propagation but not for 
    an estimation algorithm because of missing redundancy
    """
    def __init__(self):
        super().__init__()

    @Model.is_child_model(Atmosphere_SWAT_V2009)
    def atmosphere(self) -> Atmosphere_SWAT_V2009:
        """
        :return: SWAT V2009 atmosphere model 
        :rtype: Atmosphere_V2009
        """

    @Model.is_child_model(Soil_SWAT_V2009_EPIC)
    def soil(self) -> Soil_SWAT_V2009_EPIC:
        """
        :return: SWAT V2009 soil model
        :rtype: Soil_V2009
        """

    @Model.is_child_model(ManagementV1_JR)
    def management(self) -> ManagementV1_JR:
        """
        :return: field management model
        :rtype: ManagementJR
        """

    def initialize(self, epoch):
        """
        Initialization of child models

        :param epoch: initialization epoch
        :type epoch: datetime.date
        """
        super().initialize(epoch)
        self.management.initialize(epoch)
        self.atmosphere.initialize(epoch)
        self.soil.initialize(epoch)

    def update(self, epoch):
        """
        The following steps are performed

        * update of the atmosphere model components
        * update of the soil model components 
          * considering soil crop-cover (e.g. for evapotranspiration and temperature)
          * compute soil supply based on crop demand and soil state
        * update of the crop model components (including demands)
          * compute and set the actual crop uptake

        :param epoch: current evaluation epoch
        :type epoch: datetime.date
        """
        super().update(epoch)
        self.management.update(epoch)
        self.crop_rotation.update(epoch)
        self.atmosphere.update(epoch)
        self.soil.update(epoch)
        if self.crop_rotation.crop_present:
            for cmdl in self.crop_rotation.current_crops.values():
                cmdl.update(epoch)
