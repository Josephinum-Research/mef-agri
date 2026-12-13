from .....interfaces import TaskInterface
from .....base import Model, Quantities as Q
from .....utils import Units as U
from ......evaluation.stats_utils import DISTRIBUTIONS as D
from ......farming.tasks.sowing import Sowing, SowingAmount, SowingDensity

class Interface(TaskInterface):
    def __init__(self):
        super().__init__()
        self.data_source_id = Sowing.__name__
        self.add_quantity(
            'sowing_amount', Q.OBS, U.kg_ha, 
            model_hints=['zone', 'management', 'sowing']
        )

    def _process_appl(self, appl, meta, epoch):
        if isinstance(appl, SowingAmount):
            samnt = U.convert(appl.amount.value, appl.amount.unit, U.kg_ha)
        elif isinstance(appl, SowingDensity):
            dens = U.convert(appl.density.value, appl.density.unit, U.n_ha)
            tgw = U.convert(appl.tgw.value, appl.tgw.unit, U.kg)
            samnt = dens * tgw
        sa = self.get_qdef('sowing_amount', Q.OBS)
        sa.values.append(samnt)
        sa.epochs.append(epoch)
        if not sa.distributions:
            sa.distributions = {'distr_id': D.GAMMA_1D, 'std': 5.}
        self.set_qdef('sowing_amount', Q.OBS, sa)

        cmodel:Model = meta[self.META_KEY_CMODEL]
        cmid = self.crop_model_id(
            appl.crop.value, appl.cultivar.value, epoch, add=True
        )
        for mid in cmodel.model_tree.model_ids_intern:
            mdl = cmodel.model_tree.get_model(mid)
            if hasattr(mdl, 'DEFAULT_PARAM_VALUES'):
                self._loop_mqs(
                    mdl, cmid, mid, epoch, 
                    mdl.DEFAULT_PARAM_VALUES[appl.crop.value]
                )
            if hasattr(mdl, 'INITIAL_STATE_VALUES'):
                self._loop_mqs(
                    mdl, cmid, mid, epoch,
                    mdl.INITIAL_STATE_VALUES[appl.crop.value]
                )

    def _loop_mqs(self, model:Model, cmid:str, mid:str, epoch:str, mqdict:dict):
        for pname, dpdef in mqdict.items():
            self.add_quantity(
                pname, 
                Q.PARAM, 
                model.model_tree.get_qinfos(pname, mid
                )['unit'],
                model_id=mid,
                cmid=cmid
            )
            pdef = self.get_qdef(pname, Q.PARAM, cmid=cmid)
            pdef.values.append(dpdef['value'])
            pdef.epochs.append(epoch)
            pdef.distributions = dpdef['distr']
            self.set_qdef(pname, Q.PARAM, pdef, cmid=cmid)