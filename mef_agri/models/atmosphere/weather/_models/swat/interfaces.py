import numpy as np

from ......models.interfaces import Interface
from .....utils import Units as U
from .....base import Quantities as Q
from ......data.geosphere_austria.inca.interface import INCAInterface
from ......data.geosphere_austria.inca.inca import INCALABELS
from ......evaluation.stats_utils import DISTRIBUTIONS as D


class INCA2SWAT(Interface):
    def __init__(self, model_id):
        super().__init__(model_id)
        self.data_source_id = INCAInterface.data_source_id

        from ......evaluation.mdef import ModelTreeDefinition
        from . import Weather_V2009
        
        self._M = Weather_V2009
        omap = {
            self._M.temperature_min.__name__: U.degC,
            self._M.temperature_max.__name__: U.degC,
            self._M.temperature_mean.__name__: U.degC,
            self._M.dewpoint_mean.__name__: U.degC,
            self._M.precipitation_sum.__name__: U.mm_m2xday,
            self._M.radiation_sum.__name__: U.Wh_m2xday,
            self._M.humidity_min.__name__: U.frac,
            self._M.humidity_max.__name__: U.frac,
            self._M.humidity_mean.__name__: U.frac,
            self._M.wind_speed_mean.__name__: U.m_s,
            self._M.pressure_msl_mean.__name__: U.kPa,
        }
        self._obs:dict[str, ModelTreeDefinition.MQDefinition] = {}
        for oname, ounit in omap.items():
            self._obs[oname] = ModelTreeDefinition.MQDefinition(
                self.model_id, Q.OBS, oname, ounit
            )

        pmap = {
            self._M.temperature_mean_annual.__name__: U.degC,
            self._M.height_temp_obs.__name__: U.m,
            self._M.height_hum_obs.__name__: U.m,
            self._M.height_wind_obs.__name__: U.m
        }
        self._param:dict[str, ModelTreeDefinition.MQDefinition] = {}
        for pname, punit in pmap.items():
            self._param[pname] = ModelTreeDefinition.MQDefinition(
                self.model_id, Q.PARAM, pname, punit
            )

    def process_data(self, data, mdef):
        ########################################################################
        # observation epochs and values
        for epoch, zvals in data.items():
            for obs in self._obs.values():
                obs.epochs.append(epoch)

            tvals = list(zvals[INCALABELS.TEMPERATURE].values())
            hvals = list(zvals[INCALABELS.HUMIDITY].values())
            wse = list(zvals[INCALABELS.WIND_EAST].values())
            wsn = list(zvals[INCALABELS.WIND_NORTH].values())
            wvals = np.power(np.power(wse, 2.) + np.power(wsn, 2.), 0.5)
            self._obs[self._M.temperature_min.__name__].values.append(
                round(np.nanmin(tvals), 2)
            )
            self._obs[self._M.temperature_max.__name__].values.append(
                round(np.nanmax(tvals), 2)
            )
            self._obs[self._M.temperature_mean.__name__].values.append(
                round(np.nanmean(tvals), 2)
            )
            self._obs[self._M.humidity_min.__name__].values.append(
                round(np.nanmin(hvals), 3)
            )
            self._obs[self._M.humidity_max.__name__].values.append(
                round(np.nanmax(hvals), 3)
            )
            self._obs[self._M.humidity_mean.__name__].values.append(
                round(np.nanmean(hvals), 3)
            )
            self._obs[self._M.wind_speed_mean.__name__].values.append(
                round(np.nanmean(wvals), 2)
            )
            self._obs[self._M.dewpoint_mean.__name__].values.append(
                round(np.nanmean(list(zvals[INCALABELS.DEWPOINT].values())), 2)
            )
            self._obs[self._M.pressure_msl_mean.__name__].values.append(
                round(np.nanmean(list(zvals[INCALABELS.PRESSURE].values())), 4)
            )
            # NOTE precipitation is not converted from kg/m2 (INCA) to mm/m2 
            # (i.e. l/m2) as the density is ~1 kg/l (range from ~0.9998 to 
            # ~0.995 depending on temperature)
            self._obs[self._M.precipitation_sum.__name__].values.append(
                round(np.nansum(
                    list(zvals[INCALABELS.PRECIPITATION].values())
                ), 1)
            )
            # NOTE radiation sum is not converted because an hourly value for 
            # W_m2 is equal to Wh_m2 and due to the summation (~integration) 
            # over a day (i.e. 24 hours) the result has unit Wh_m2xday
            self._obs[self._M.radiation_sum.__name__].values.append(
                round(np.nansum(list(zvals[INCALABELS.RADIATION].values())), 3)
            )

        ########################################################################
        # observation distributions
        self._obs[self._M.temperature_min.__name__].distributions = {
            'distr_id': D.NORMAL_1D, 'std': 1.
        }
        self._obs[self._M.temperature_mean.__name__].distributions = {
            'distr_id': D.NORMAL_1D, 'std': 1.
        }
        self._obs[self._M.temperature_max.__name__].distributions = {
            'distr_id': D.NORMAL_1D, 'std': 1.
        }
        self._obs[self._M.humidity_min.__name__].distributions = {
            'distr_id': D.GAMMA_1D, 'std': 0.003
        }
        self._obs[self._M.humidity_mean.__name__].distributions = {
            'distr_id': D.GAMMA_1D, 'std': 0.003
        }
        self._obs[self._M.humidity_max.__name__].distributions = {
            'distr_id': D.GAMMA_1D, 'std': 0.003
        }
        self._obs[self._M.precipitation_sum.__name__].distributions = {
            'distr_id': D.GAMMA_1D, 'std': 1.
        }
        self._obs[self._M.radiation_sum.__name__].distributions = {
            'distr_id': D.GAMMA_1D, 'std': 5.
        }
        self._obs[self._M.dewpoint_mean.__name__].distributions = {
            'distr_id': D.NORMAL_1D, 'std': 1.
        }
        self._obs[self._M.wind_speed_mean.__name__].distributions = {
            'distr_id': D.GAMMA_1D, 'std': 0.3
        }
        self._obs[self._M.pressure_msl_mean.__name__].distributions = {
            'distr_id': D.GAMMA_1D, 'std': 1.
        }

        ########################################################################
        # parameters
        self._param[self._M.temperature_mean_annual.__name__].epochs = \
            mdef.initial_epoch
        self._param[self._M.temperature_mean_annual.__name__].values = round(
            np.mean(self._obs[self._M.temperature_mean.__name__].values), 
            2
        )
        self._param[self._M.temperature_mean_annual.__name__].distributions = {
            'distr_id': D.NORMAL_1D, 'std': 1.
        }

        self._param[self._M.height_hum_obs.__name__].epochs = mdef.initial_epoch
        self._param[self._M.height_hum_obs.__name__].values = 2.
        self._param[self._M.height_hum_obs.__name__].distributions = {
            'distr_id': D.GAMMA_1D, 'std': 0.01
        }

        self._param[self._M.height_temp_obs.__name__].epochs = \
            mdef.initial_epoch
        self._param[self._M.height_temp_obs.__name__].values = 2.
        self._param[self._M.height_temp_obs.__name__] = {
            'distr_id': D.GAMMA_1D, 'std': 0.01
        }

        self._param[self._M.height_wind_obs.__name__].epochs = \
            mdef.initial_epoch
        self._param[self._M.height_wind_obs.__name__].values = 2.
        self._param[self._M.height_wind_obs.__name__] = {
            'distr_id': D.GAMMA_1D, 'std': 0.01
        }

        ########################################################################
        # update mdef and return it
        for obs in self._obs.values():
            mdef[obs.mdef_key] = obs
        for param in self._param.values():
            mdef[param.mdef_key] = param
        return mdef
