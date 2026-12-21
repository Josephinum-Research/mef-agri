from .....base import Quantities as Q
from .....utils import Units as U
from .....interfaces import TaskInterface
from ......evaluation.stats_utils import DISTRIBUTIONS as D
from ......farming.tasks.sowing import Sowing, SowingAmount, SowingDensity


class Sowing2EPIC(TaskInterface):
    def __init__(self, model_id):
        super().__init__(model_id)
        self.data_source_id = Sowing.__name__

    def _process_appl(self, appl, epoch, mdef):
        c1 = appl.crop == mdef.model_tree.extra_infos['crop']
        c2 = epoch == mdef.model_tree.extra_infos['sowing_date']
        if not (c1 and c2):
            return mdef

        from . import Roots
        ibm = mdef.MQDefinition(
            self.model_id, Q.STATE, Roots.biomass.__name__, U.t_ha
        )
        mdef[ibm.mdef_key].epochs.append(epoch)
        if isinstance(appl, SowingAmount):
            sa = U.convert(appl.amount.value, appl.amount.unit, ibm.unit)
        elif isinstance(appl, SowingDensity):
            dens = U.convert(
                appl.density.valid_units, appl.density.unit, U.n_ha
            )
            tgw = U.convert(appl.tgw.value, appl.tgw.unit, U.t)
            sa = dens * tgw
        mdef[ibm.mdef_key].values.append(sa)
        mdef[ibm.mdef_key].distributions.append({
            'distr_id': D.GAMMA_1D, 'std': sa * 0.05
        })

        return mdef
