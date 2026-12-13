import pandas as pd
from datetime import date
from importlib import import_module


class CropRotation(object):
    """
    This class is responsible for 
    
    * the initialization of the crop models and the connection of its model tree with the model tree of the top-level zone model (at the day of sowing)
    * the disconnnection of the model trees at the day of harvest

    There can be multiple crops at a time in zone (e.g. for catch crop mixtures) 
    but it is not supported that vegetation periods do overlay each other.
    I.e. there have to be distinct time windows defined by sowing and harvest 
    in which it is possible to have multiple crop models.

    """
    def __init__(self, zone):
        from .zone.base import Zone
        from .base import Model

        self._zmdl:Zone = zone
        self._cmdls:dict[str, Model] = {}
        self._data:pd.DataFrame = None
        self._crpprs:bool = False
        self._crpsow:bool = False

    @property
    def crop_present(self) -> bool:
        """
        :return: indicator if a crop is present in the currently considedered zone of a field (on the day of sowing this indicator returns ``False``!)
        :rtype: bool
        """
        if self.crop_sown:
            return False
        return self._crpprs

    @crop_present.setter
    def crop_present(self, val):
        self._crpprs = val
    
    @property
    def crop_sown(self) -> bool:
        """
        :return: indicator if crop is sown at current day (i.e. only ``True`` on the date of sowing)
        :rtype: bool
        """
        return self._crpsow

    @crop_sown.setter
    def crop_sown(self, val):
        self._crpsow = val
    
    @property
    def current_crops(self) -> dict:
        """
        :return: crop models of currently present crops
        :rtype: dict[str, mef_agri.models.base.Model]
        """
        return self._cmdls

    @current_crops.setter
    def current_crops(self, val):
        self._cmdls = val

    def add_data(self, data:pd.DataFrame) -> None:
        """
        Add a crop/vegetation period or also multiple of them to the crop 
        rotation. 
        The provided dataframe should match the structure/column names from  
        :func:`mef_agri.evaluation.db.DBSchema.table_croprot`.

        :param data: dataframe with data to define vegetation periods
        :type data: pandas.DataFrame
        """
        if self._data is None:
            self._data = data
        else:
            self._data = pd.concat([self._data, data], ignore_index=True)

    def update(self, epoch:date) -> None:
        """
        Is called in the update method of the top-level zone model of a 
        model-tree.

        :param epoch: current evaluation epoch
        :type epoch: datetime.date
        """
        from .base import Model

        self.crop_sown = False
        ep = epoch.isoformat()
        if ep in self._data['epoch_start'].values:
            if self.crop_present:
                msg = 'Vegetation periods must not overlay!'
                raise ValueError(msg)

            self.crop_sown, self.crop_present = True, True
            for row in self._data[self._data['epoch_start'] == ep].itertuples():
                cmdl:Model = getattr(
                    import_module(row.crop_model_module), row.crop_model
                )(model_name=row.mid)
                cmdl.initialize(date.fromisoformat(ep))
                cmdl.model_tree.n_particles = self._zmdl.model_tree.n_particles
                cmdl.model_tree.extra_infos['crop'] = row.crop
                cmdl.model_tree.extra_infos['cultivar'] = row.cultivar
                self._zmdl.model_tree.connnect(cmdl.model_tree)
                self.current_crops[row.mid] = cmdl

        elif ep in self._data['epoch_end'].values:
            if not self.crop_present:
                msg = 'Cannot remove crops (models) from zone because nothing '
                msg += 'is present!'
                raise ValueError(msg)
            
            for cmdl in self.current_crops.values():
                self._zmdl.model_tree.disconnect(cmdl.model_tree)
            self.current_crops = {}
            self.crop_present = False
