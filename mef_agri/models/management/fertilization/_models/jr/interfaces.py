from .....base import Quantities as Q
from .....utils import Units as U
from .....interfaces import TaskInterface
from ......evaluation.stats_utils import DISTRIBUTIONS as D
from ......farming.fertilizers import Fertilizer
from ......farming.tasks.fertilization import (
    MineralFertilization, FertilizerAmount
)


class Interface(TaskInterface):
    def __init__(self, model_id):
        super().__init__(model_id)
        self.data_source_id = MineralFertilization.__name__

        from ......evaluation.mdef import ModelTreeDefinition
        from . import Mineral_N_Fertilization as MNFModel
        self._no3 = ModelTreeDefinition.MQDefinition(
            self.model_id, Q.OBS, MNFModel.NO3_applied.__name__, U.kg_ha
        )
        self._nh4 = ModelTreeDefinition.MQDefinition(
            self.model_id, Q.OBS, MNFModel.NH4_applied.__name__, U.kg_ha

        )

        self._cno3:float = None
        self._cnh4:float = None
        self._cep:str = None

    def _process_appl(self, appl, epoch, mdef):
        if not isinstance(appl, FertilizerAmount):
            return

        if (self._cep is None) or (epoch != self._cep):
            if (self._cfa is not None):
                mdef[self._no3.mdef_key].epochs.append(self._cep)
                mdef[self._no3.mdef_key].values.append(self._cno3)
                mdef[self._no3.mdef_key].distributions.append({
                    'distr_id': D.GAMMA_1D, 'std': self._cno3 * 0.05
                })
                mdef[self._nh4.mdef_key].epochs.append(self._cep)
                mdef[self._nh4.mdef_key].values.append(self._cnh4)
                mdef[self._nh4.mdef_key].distributions.append({
                    'distr_id': D.GAMMA_1D, 'std': self._cnh4 * 0.05
                })

            self._cep = epoch
            self._cno3, self._cnh4 = 0., 0.

        fert:Fertilizer = Fertilizer.from_json(appl.fertilizer_params.value)
        fert.name = appl.fertilizer_name.value
        self._cno3 += fert.NO3 * appl.amount.value
        self._cnh4 += fert.NH4 * appl.amount.value
