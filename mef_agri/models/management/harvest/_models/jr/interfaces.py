from .....interfaces import TaskInterface
from .....base import Quantities as Q
from .....utils import Units as U
from ......farming.tasks.harvest import Harvest, CYield
from ......evaluation.mdef import ModelTreeDefinition
from ......evaluation.stats_utils import DISTRIBUTIONS as D


class Interface(TaskInterface):
    def __init__(self, model_id):
        super().__init__(model_id)
        self.data_source_id = Harvest.__name__

    def _process_appl(self, appl, epoch, mdef):
        if not isinstance(appl, CYield):
            return mdef

        from . import Harvest as HarvestModel
        cyd = ModelTreeDefinition.MQDefinition(
            self.model_id, Q.OBS, HarvestModel.cyield.__name__, U.kg_ha
        )
        cy = U.convert(appl.crop_yield.value, appl.crop_yield.unit, cyd.unit)
        rrd = ModelTreeDefinition.MQDefinition(
            self.model_id, Q.OBS, HarvestModel.residues_removed.__name__, U.frac
        )
        mdef[cyd.mdef_key].epochs.append(epoch)
        mdef[cyd.mdef_key].values.append(cy)
        mdef[cyd.mdef_key].distributions.append({
            'distr_id': D.GAMMA_1D, 
            'std': cy * 0.1
        })
        mdef[rrd.mdef_key].epochs.append(epoch)
        mdef[rrd.mdef_key].values.append(
            U.convert(
                appl.residues_removed.value, 
                appl.residues_removed.unit, 
                rrd.unit
            )
        )
        mdef[rrd.mdef_key].distributions.append({
            'distr_id': D.TRUNCNORM_1D,
            'std': 0.01,
            'lb': 0.,
            'ub': 1.
        })

        return mdef
