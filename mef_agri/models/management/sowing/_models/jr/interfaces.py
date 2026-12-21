from .....interfaces import TaskInterface
from .....base import Quantities as Q
from .....utils import Units as U
from ......evaluation.stats_utils import DISTRIBUTIONS as D
from ......evaluation.mdef import ModelTreeDefinition
from ......farming.tasks.sowing import Sowing, SowingAmount, SowingDensity


class Interface(TaskInterface):
    def __init__(self, model_id):
        super().__init__(model_id)
        self.data_source_id = Sowing.__name__

        from . import Sowing as SowingModel
        self._sa = ModelTreeDefinition.MQDefinition(
            self.model_id, Q.OBS, SowingModel.sowing_amount.__name__, U.kg_ha
        )

        self._cep:str = None
        self._csa:float = None

    def _process_appl(self, appl, epoch, mdef):
        if (self._cep is None) or (epoch != self._cep):
            if (self._csa is not None):
                mdef[self._sa.mdef_key].epochs.append(self._cep)
                mdef[self._sa.mdef_key].values.append(self._csa)
                mdef[self._sa.mdef_key].distributions.append({
                    'distr_id': D.GAMMA_1D,
                    'std': self._csa * 0.05
                })

            self._cep = epoch
            self._csa = 0.

        if isinstance(appl, SowingAmount):
            self._csa += U.convert(
                appl.amount.value, appl.amount.unit, self._sa.unit
            )
        elif isinstance(appl, SowingDensity):
            dens = U.convert(
                appl.density.valid_units, appl.density.unit, U.n_ha
            )
            tgw = U.convert(appl.tgw.value, appl.tgw.unit, U.kg)
            self._csa += (dens * tgw)

        return mdef
