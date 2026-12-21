from ...sowing import SowingV1_JR
from ...fertilization import NMinFertilizationV1_JR
from ...harvest import HarvestV1_JR
from ....base import Model


class ManagementV1(Model):
    @Model.is_child_model(SowingV1_JR)
    def sowing(self) -> SowingV1_JR:
        """
        :return: sowing-model
        :rtype: SowingV1_JR
        """

    @Model.is_child_model(HarvestV1_JR)
    def harvest(self) -> HarvestV1_JR:
        """
        :return: harvest-model
        :rtype: HarvestV1_JR
        """

    @Model.is_child_model(NMinFertilizationV1_JR)
    def nmin_fert(self) -> NMinFertilizationV1_JR:
        """
        :return: mineral nitrogen fertilization (NO3 and NH4)
        :rtype: NMinFertilizationV1_JR
        """

    def initialize(self, epoch):
        super().initialize(epoch)
        self.sowing.initialize(epoch)
        self.nmin_fert.initialize(epoch)
        self.harvest.initialize(epoch)

    def update(self, epoch):
        super().update(epoch)
        self.sowing.update(epoch)
        self.nmin_fert.update(epoch)
        self.harvest.update(epoch)