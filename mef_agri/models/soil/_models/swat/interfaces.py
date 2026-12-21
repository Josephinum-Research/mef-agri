from .ptfs import (
    OENORM_L1050, HYDRCOND_TOTH2015, ROOTDEPTH_NESTROY11, BULKDENS_HOLLIS12
)
from ....base import Quantities as Q
from ....utils import Units as U
from ....interfaces import Interface
from .....data.ebod_austria.interface import EbodInterface
from .....data.ebod_austria.ebod import EBOD_DATA
from .....evaluation.stats_utils import DISTRIBUTIONS as D


class Ebod2SWAT_V1(Interface):
    def __init__(self, model_id):
        super().__init__(model_id)
        self.data_source_id = EbodInterface.data_source_id

    def process_data(self, data, mdef):
        from . import Soil_V2009_EPIC as Model
        from .....evaluation.mdef import ModelTreeDefinition

        epoch = list(data.keys())[0]
        zvals = list(data.values())[0]
        sv = zvals[EBOD_DATA.SOIL_VAR]
        sb = zvals[EBOD_DATA.SOIL_BASE]
        hv = zvals[EBOD_DATA.HUMUS_VAL]

        cc = ModelTreeDefinition.MQDefinition(
            self.model_id, Q.PARAM, Model.clay_content.__name__, U.frac
        )
        cc.epochs = epoch
        cc.values = OENORM_L1050.get_clay_content(sv)
        cc.distributions = {
            'distr_id': D.TRUNCNORM_1D,
            'std': OENORM_L1050.get_clay_content_std(sv),
            'lb': 0., 
            'ub': 1.
        }
        mdef[cc.mdef_key] = cc

        sc = ModelTreeDefinition.MQDefinition(
            self.model_id, Q.PARAM, Model.sand_content.__name__, U.frac
        )
        sc.epochs = epoch
        sc.values = OENORM_L1050.get_sand_content(sv)
        sc.distributions = {
            'distr_id': D.TRUNCNORM_1D,
            'std': OENORM_L1050.get_sand_content_std(sv),
            'lb': 0.,
            'ub': 1.
        }
        mdef[sc.mdef_key] = sc

        hc = ModelTreeDefinition.MQDefinition(
            self.model_id, Q.PARAM, Model.hydraulic_conductivity_sat.__name__,
            U.mm_day
        )
        hc.epochs = epoch
        hc.values = HYDRCOND_TOTH2015.get_hydrcond_satsoil(sv)
        hc.distributions = {
            'distr_id': D.GAMMA_1D,
            'std': HYDRCOND_TOTH2015.get_hydrcond_satsoil_std(sv)
        }
        mdef[hc.mdef_key] = hc

        rd = ModelTreeDefinition.MQDefinition(
            self.model_id, Q.PARAM, Model.rooting_depth_max.__name__, U.m
        )
        rd.epochs = epoch
        rd.values = ROOTDEPTH_NESTROY11.get_rootdepth(sb)
        rd.distributions = {
            'distr_id': D.GAMMA_1D,
            'std': ROOTDEPTH_NESTROY11.get_rootdepth_std(sb)
        }
        mdef[rd.mdef_key] = rd

        bd = ModelTreeDefinition.MQDefinition(
            self.model_id, Q.PARAM, Model.bulk_density.__name__, U.g_cm3
        )
        bd.epochs = epoch
        bd.values = BULKDENS_HOLLIS12.get_bulk_density(sv, hv)
        bd.distributions = {
            'distr_id': D.GAMMA_1D,
            'std': BULKDENS_HOLLIS12.get_bulk_density_std()
        }
        mdef[bd.mdef_key] = bd

        dr = ModelTreeDefinition.MQDefinition(
            self.model_id, Q.PARAM, Model.decomposition_res_opt.__name__, 
            U.per_day
        )
        dr.epochs = epoch
        dr.values = 0.05
        dr.distributions = {
            'distr_id': D.TRUNCNORM_1D,
            'std': 0.003,
            'lb': 0.,
            'ub': 1.
        }
        mdef[dr.mdef_key] = dr

        mo = ModelTreeDefinition.MQDefinition(
            self.model_id, Q.PARAM, Model.mineralization_opt.__name__, U.per_day
        )
        mo.epochs = epoch
        mo.values = 1e-4
        mo.distributions = {
            'distr_id': D.TRUNCNORM_1D,
            'std': 3e-5,
            'lb': 0.,
            'ub': 1.
        }

        return mdef
