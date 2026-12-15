import datetime as dt
from pandas import DataFrame
from inspect import isclass
from copy import deepcopy
from importlib import import_module


class EvalSetup(object):
    def __init__(self, edb, prj, field, zoning_folder_id):
        """
        TODO
        """
        from .db import EvalDB
        from .zoning import Zoning
        from ..farming.tasks import ProjectTasksExtension

        self._edb:EvalDB = edb
        self._prj:ProjectTasksExtension = prj
        self._field:str = field
        self._zfid:str = zoning_folder_id
        self._zoning:Zoning = self._edb.zoning_data.get_zoning_by_id(
            field, zoning_folder_id
        )

        # other internal variables
        self._ins_cmds:list[str] = []
        self._zinfos:DataFrame = None
        self._zdata:dict = {}
        self._mdlifs:dict = {}

    @property
    def zoned_data(self) -> dict:
        """
        Dictionary holding all zoned data being available after calling 
        :func:`initialize`.

        * first level 
        
            * keys corresponds to the :func:`mef_agri.data.interface.data_source_id`
            * values are again dictionaries

        * second level

            * keys correspond to data epochs
            * values are again dictionaries

        * third level if data-source represents a task is a dictionary with

            * key ``'numvals'`` with value being output of :func:`mef_agri.evaluation.zoning.utils.compute_zone_values` for the task (i.e. zoned values for all numeric values of all applications in a task)
            * key ``'metadata'`` with value being :func:`mef_agri.farming.tasks.Task.metadata` (i.e. contains all information about task and contained applications/numeric values)

        * third level for other data-sources

            * if a data-source is not further divided into data-types, the value equals the output of :func:`mef_agri.evaluation.zoning.utils.compute_zone_values`
            * else TODO

        :return: dictionary containing zoned data for all available data-sources
        :rtype: dict
        """
        return self._zdata

    @property
    def model_interfaces(self) -> dict:
        """
        Dictionary which is created after calling :func:`initialize`

        * keys - model-ids
        * values - ``list`` containing instances of :class:`mef_agri.models.interfaces.Interface`

        :return: dictionary containing the interfaces which can be used for a model in the model-tree to derive input quantities
        :rtype: dict
        """
        return self._mdlifs

    def initialize(self, zmodel, cmodels, info=None):
        """
        Initialize the evaluation setup.

        The evaluation interval (i.e. first and last epoch) will be deduced from 
        the zoning specified with ``field`` and ``zoning_folder_id`` provided 
        in the constructor.

        ``cmodels`` can exhibit three structures

        * if it is provided as one crop-model, the same crop-model will be used for all vegetation periods in the desired evaluation-run
        * if it is provided as dictionary the keys have to represent the sowing-dates and for the values two further possibilities exist

            * if the values are crop-models, they will be used in the corresponding vegetation periods (also if multiple crops are sown, e.g. catch crops)
            * if the values are arrays, the elements of such an array are again dictionaries with keys ``'crop'``, ``'cultivar'``, ``'cmodel'`` (class)

        A crop-model in ``cmodels`` can be the class or also an instance. 
        If it is an instance, only the ``__class__`` attribute will be used 
        (i.e. it does not make sense to provide any further information in the 
        instance).
        The same holds for ``zmodel``.

        :param zmodel: zone model which should be used for the evaluation
        :type zmodel: Model
        :param cmodels: crop model(s) which should be used for the evaluation
        :type cmodels: Model | dict[str, Model] | dict[str, list[dict]]
        :param info: information which should be tagged to the evaluation, defaults to None
        :type info: str, optional
        """
        def find_bases(cls, bases:list) -> list:
            for base in cls.__bases__:
                bases.append(base)
                bases = find_bases(base)
            return bases

        from .zoning.utils import compute_zone_values, ZONE_VALUE_METHOD
        from ..farming.tasks.sowing import Sowing
        from ..farming.tasks.harvest import Harvest
        from ..models.base import Model
        from ..models.interfaces import Interface, TaskInterface

        ########################################################################
        # (re)initialize required variables
        self._ins_cmds = []  # clear already available insert commands
        self._zdata = {}  # clear already zoned data
        self._mdlifs = {}  # clear already found interfaces
        
        # set up dataframe containing all infos on zones
        self._zinfos = self._edb.queries.zids_zones_by_field_zoning(
            self._field, self._zfid
        )
        last_eid = self._edb.number_of_rows(self._edb.schema.table_evals.name)
        self._zinfos['eid'] = [
            last_eid + i + 1 for i in range(len(self._zinfos))
        ]
        if isclass(zmodel):
            zmodel = zmodel()
        else:
            zmodel = zmodel.__class__()
        self._zinfos['zmodel'] = [
            deepcopy(zmodel) for i in range(len(self._zinfos))
        ]

        ########################################################################
        # create general evaluation information
        zmname = self._zinfos['zmodel'].values[0].__class__.__name__
        zmmodule = self._zinfos['zmodel'].values[0].__class__.__module__
        for zcont in self._zinfos.itertuples():
            self._ins_cmds.append(
                self._edb.schema.table_evals.sql_insert(
                    eid=getattr(zcont, 'eid'),
                    zid=getattr(zcont, 'zid'), 
                    epoch_start=self._zoning.valid_from.isoformat(),
                    epoch_end=self._zoning.valid_until.isoformat(),
                    zone_model=zmname,
                    zone_model_module=zmmodule,
                    info=info if info is not None else '---'
                )
            )

        ########################################################################
        # process tasks to get crop-rotation information and whole model-tree
        tasks = self._prj.get_tasks(
            self._field, self._zoning.valid_from, self._zoning.valid_until
        )[self._field]

        sowinfo_init = {
            'epoch': None,
            'crops': [],
            'cultivars': [],
            'cmodels': [],
            'mids': []
        }
        sowinfo, nthcrop = None, 1
        for etasks in tasks.values():
            for tname, task in etasks.items():
                epoch = task.date_begin.isoformat()

                ################################################################
                # determine vegetation periods
                if tname == Sowing.__name__:
                    if sowinfo is not None:
                        msg = 'There is already a sowing task done from '
                        msg += f'on field {self._field} from '
                        msg += f'{sowinfo['epoch']} with no associated '
                        msg += 'harvest-task - cannot add another Sowing-task!'
                        raise ValueError(msg)
                    sowinfo = deepcopy(sowinfo_init)

                    sowinfo['epoch'] = deepcopy(epoch)
                    for appl in task.applications:
                        sowinfo['crops'].append(appl.crop.value)
                        sowinfo['cultivars'].append(appl.cultivar.value)
                        if isinstance(cmodels, dict):
                            cminfo = cmodels[epoch]
                            if isinstance(cminfo, list):
                                for partcrop in cminfo:
                                    c1 = partcrop['crop'] == appl.crop.value
                                    c2 = partcrop['cultivar'] == \
                                         appl.cultivar.value
                                    if c1 and c2:
                                        cmodel = partcrop['cmodel']
                                # TODO check if a model is provided for all 
                                # TODO crops sown at a specific epoch
                            else:
                                cmodel = cminfo
                        else:
                            cmodel = cmodels

                        sowinfo['mids'].append(f'crop_{nthcrop}')
                        if isclass(cmodel):
                            sowinfo['cmodels'].append(cmodel)
                        else:
                            sowinfo['cmodels'].append(cmodel.__class__)
                        nthcrop += 1

                elif tname == Harvest.__name__:
                    if sowinfo is None:
                        msg = 'No sowing-task has been performed on field '
                        msg += f'{self._field_} - '
                        msg += ' cannot add another Harvest-task!'
                        raise ValueError(msg)

                    for zcont in self._zinfos.itertuples():
                        for i in range(len(sowinfo['mids'])):
                            cmobj:Model = sowinfo['cmodels'][i](
                                model_name=sowinfo['mids'][i]
                            )
                            cmobj.model_tree.extra_infos = {
                                'sowing_date': sowinfo['epoch'],
                                'harvest_date': epoch,
                                'crop': sowinfo['crops'][i],
                                'cultivar': sowinfo['cultivars'][i]
                            }
                            zix = self._zinfos['zid'] == zcont.zid
                            zmdl:Model = self._zinfos[zix]['zmodel']
                            zmdl.model_tree.connnect(cmobj.model_tree)
                            self._zinfos.loc[zix, 'zmodel'] = zmdl

                            cmname = sowinfo['cmodels'][i].__name__
                            cmmodule = sowinfo['cmodels'][i].__module__
                            self._ins_cmds.append(
                                self._edb.schema.table_croprot.sql_insert(
                                    eid=zcont.eid,
                                    crop=sowinfo['crops'][i],
                                    cultivar=sowinfo['cultivars'][i],
                                    crop_model=cmname,
                                    crop_model_module=cmmodule,
                                    mid=sowinfo['mids'],
                                    epoch_start=sowinfo['epoch'][i],
                                    epoch_end=epoch
                                )
                            )

                    sowinfo = None

                ################################################################
                # compute zoned numeric values for the task and provide it 
                # to self._zdata together with the metadata
                if not tname in self._zdata.keys():
                    self._zdata[tname] = {}
                self._zdata[tname][epoch] = {
                    'numvals': compute_zone_values(
                        task, self._zoning, method=ZONE_VALUE_METHOD.MEDIAN
                    ),
                    'metadata': deepcopy(task.metadata)
                }

        ########################################################################
        # - find possible interfaces for models in model tree
        # - set default parameters/states if available for a model
        dids_avlbl = self._prj.project.queries.interfaces()[
            self._prj.project.schema.COLS.TDS.DID
        ].values.tolist()
        create_mdlifs = True
        for zcont in self._zinfos.itertuples():
            zmdl:Model = zcont.zmodel
            zmdl.model_tree.iterate_connected_trees = True
            zmdl.model_tree.iteration_start = None
            zmdl.model_tree.iteration_direction = zmdl.model_tree.IDIR_DOWN
            zmdl.model_tree.iteration_order = zmdl.model_tree.IORDER_H

            for model in zmdl.model_tree:
                if model.interface_module is None:
                    continue

                # find interfaces (i.e. child classes of `Interface`) in the 
                # provided module
                ifm = import_module(model.interface_module)
                for cont in ifm.__dict__.values():
                    if not isclass(cont):
                        continue
                    bases = find_bases(cont)
                    if not (Interface in bases):
                        continue
                    if (
                        (TaskInterface in bases) or 
                        (cont.data_source_id in dids_avlbl)
                    ):
                        if create_mdlifs:
                            if not (model.model_id in self._mdlifs.keys()):
                                self._mdlifs[model.model_id] = []
                            self._mdlifs[model.model_id].append(cont)

            create_mdlifs = False

    def set_up(self, ifsel:dict):
        """
        ``ifsel`` contains the interfaces which should be used for the models 
        in :func:`model_interfaces`.
        I.e. the model-ids/keys in ``ifsel`` and :func:`model_interfaces` have 
        to match!

        :param ifprefs: TODO
        :type ifprefs: dict
        """
        pass

    def _process_data(self):
        from .zoning.utils import compute_zone_values
            
        data = self._prj.project.get_data(
            self._zoning.valid_from, self._zoning.valid_until, 
            dids=list(self._dintfs.keys()), fields=self._field
        )
            
        init_epoch = (
            self._zoning.valid_from - dt.timedelta(days=1.)
        ).isoformat()
        for zcont in self._zinfos.itertuples():
            # initialize reset mq-definitions of all data-interfaces
            for intf in self._dintfs.values():
                intf.initialize_model_quantities()

            for did, ifdata in data.items():
                dif = self._prj.project.interfaces[did]   # data interface
                eif = self._dintfs[did]   # evaluation interface

                # process data depending on if it is static and if it is 
                # separated into further data-types
                zoned_data = None
                if dif.static_data and (dif.data_types is None):
                    zdata = compute_zone_values(
                        ifdata[self._field], self._zoning, 
                        zone_name=zcont.zone_name, method=eif.zone_value_method
                    )
                    zoned_data = {init_epoch: zdata}
    
                elif dif.static_data and isinstance(dif.data_types, list):
                    zoned_data = dict(zip(
                        ifdata[self._field].keys(), 
                        [None for i in range(len(ifdata[self._field]))]
                    ))
                    for dtype, dtdata in ifdata[self._field].items():
                        zdata = compute_zone_values(
                            dtdata, self._zoning, zone_name=zcont.zone_name,
                            method=eif.zone_value_method
                        )
                        zoned_data[dtype] = zdata
                    zoned_data = {init_epoch: zoned_data}
    
                else:
                    zoned_data = dict(zip(
                        ifdata[self._field].keys(),  # epochs
                        [None for i in range(len(ifdata[self._field]))]
                    ))
                    for epoch, edata in ifdata[self._field].items():
                        if dif.data_types is None:
                            zoned_data[epoch] = compute_zone_values(
                                edata, self._zoning, 
                                zone_name=zcont.zone_name,
                                method=eif.zone_value_method
                            )
                        else:
                            zoned_data[epoch] = dict(zip(
                                edata.keys(),
                                [None for i in range(len(edata))]
                            ))
                            for dtype, dtdata in edata.items():
                                zoned_data[epoch][dtype] = \
                                compute_zone_values(
                                    dtdata, self._zoning, 
                                    zone_name=zcont.zone_name,
                                    method=eif.zone_value_method
                                )
    
                eif.process_data(zoned_data)
            self._mdefs[zcont.zone_name].set_from_interfaces(
                list(self._dintfs.values())
            )

    def save_eval_defs(self):
        # TODO
        self._edb.execute_many(self._ins_cmds)
