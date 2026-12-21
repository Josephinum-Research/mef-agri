from importlib import import_module
from copy import deepcopy

from .base import Quantities as Q
from ..farming.tasks import Application, Task


class Interface(object):
    def __init__(self, model_id:str):
        self._mid:str = model_id
        self._did:str = None

    @property
    def model_id(self) -> str:
        """
        Model-id

        :return: _description_
        :rtype: str
        """
        return self._mid

    @property
    def data_source_id(self) -> str:
        """
        settable - fix it in the constructor of the child class

        Has to match :func:`mef_agri.data.interface.Interface.data_source_id` 
        of the desired data-interface.
        If it is used for tasks, it has to match the name of a class in 
        :func:`mef_agri.farming.tasks`.

        :return: id to find desired data-source
        :rtype: str
        """
        return self._did
    
    @data_source_id.setter
    def data_source_id(self, did):
        self._did = did

    def process_data(self, data:dict, mdef):
        """
        The ``data`` dictionary has to have the following structure

        * first level

            * keys - epochs
            * values - dictionaries

        * second level - case-1 (if :func:`mef_agri.data.interface.Interface.data_types` is None)

            * keys - layer-ids of georaster
            * values - representative values for the current zone

        * second level - case-2 (if :func:`mef_agri.data.interface.Interface.data_types` is specified)

            * keys - data-type names
            * values - dictionaries

        * third level - case-2

            * keys - layer-ids of georaster
            * values - representative values for the current zone

        :param data: dictionary containing zoned values (i.e. representative value for all pixels in one zone)
        :type data: dict
        :param mdef: instance containing the model-tree and model-quantity definitions
        :type mdef: mef_agri.evaluation.mdef.ModelTreeDefinition
        :return: updated instance containing the model-tree and model-quantity definitions
        :rtype: mef_agri.evaluation.mdef.ModelTreeDefinition
        """
        pass

    @classmethod
    def get_data_source_id(cls):
        return cls('').data_source_id


class TaskInterface(Interface):
    def process_data(self, data:dict, mdef):
        """
        The ``data`` dictionary has to have the following structure

        * first level

            * keys - epochs
            * values - dictionaries

                * key - ``'numvals'``
                * value - dictionary

                    * keys - names of numeric values of all applications in the current task 
                    * values - representative values for the current zone

                * key - ``'metadata'``
                * value - metadata-dict of the current task-georaster

        :param data: dictionary containing numeric-values with zoned-values and task-metadata
        :type data: dict
        :param mdef: instance containing the model-tree and model-quantity definitions
        :type mdef: mef_agri.evaluation.mdef.ModelTreeDefinition
        :return: updated instance containing the model-tree and model-quantity definitions
        :rtype: mef_agri.evaluation.mdef.ModelTreeDefinition
        """
        for epoch, tdata in data.items():
            appls = self._get_appls(tdata['numvals'], tdata['metadata'])
            for appl in appls:
                mdef = self._process_appl(appl, epoch, mdef)
        return mdef

    def _process_appl(self, appl:Application, epoch:str, mdef):
        pass

    @staticmethod
    def _get_appls(zoned_values:dict, metadata:dict) -> list[Application]:
        """
        Get application instances containing all necessary data to process the 
        interface from ``zoned_values`` and ``metadata``.
        ``zoned_values`` and ``metadata`` have to represent one task at one 
        epoch.

        :param zoned_values: representative values for pixels in a zone for all layer-ids of the task-georaster (i.e. key > layer-id, value > float)
        :type zoned_values: dict
        :param metadata: metadata-dictionary from task-georaster
        :type metadata: dict
        :return: application instances for one task and epoch
        :rtype: list[Application]
        """
        appl_names, appls = [], []
        for task_lid in zoned_values.keys():
            aname = Task.appl_name_from_layer_id(task_lid)
            if aname in appl_names:
                continue
            
            appl_names.append(aname)
            appl_def = metadata[Task.META_APPL_KEY][aname]
            # create application instance
            appl:Application = getattr(
                import_module(appl_def[Task.META_APPL_MODULE]), 
                appl_def[Task.META_APPL_NAME]
            )()
            # set up numeric values
            for numval in appl.numeric_values:
                nvdef = appl_def[Task.META_APPL_NVALS][numval.name]
                numval.value = zoned_values[nvdef[Task.META_APPL_NVALS_LID]]
                numval.unit = nvdef[Task.META_APPL_NVALS_UNIT]
            # set up descriptive values
            for descrval in appl.descriptive_values:
                descrval.value = appl_def[Task.META_APPL_DVALS][descrval.name]
            appls.append(appl)

        return appls
