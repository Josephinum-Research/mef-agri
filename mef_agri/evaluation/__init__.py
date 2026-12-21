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
        from ..models.base import Model

        self._edb:EvalDB = edb
        self._prj:ProjectTasksExtension = prj
        self._field:str = field
        self._zfid:str = zoning_folder_id
        self._zoning:Zoning = self._edb.zoning_data.get_zoning_by_id(
            field, zoning_folder_id
        )
        self._iepoch = (
            self._zoning.valid_from - dt.timedelta(days=1.)
        ).isoformat()

        # other internal variables
        self._ins_cmds:list[str] = []
        self._zinfos:DataFrame = None
        self._zdata:dict = {}
        self._mdlifs:dict = {}
        self._defzm:Model = None

    @property
    def zoned_data(self) -> dict:
        """
        Dictionary holding all zoned data being available after calling 
        :func:`initialize`.

        * first level dict 
        
            * keys corresponds to the :func:`mef_agri.data.interface.data_source_id`
            * values are again dictionaries

        * second level dict

            * keys correspond to data epochs
            * values are again dictionaries

        * third level dict - if data-source represents a task

            * key ``'numvals'`` with value being output of :func:`mef_agri.evaluation.zoning.utils.compute_zone_values` for the task (i.e. zoned values for all numeric values of all applications in a task)
            * key ``'metadata'`` with value being :func:`mef_agri.farming.tasks.Task.metadata` (i.e. contains all information about task and contained applications/numeric values)

        * third level dict - for other data-sources

            * output of :func:`mef_agri.evaluation.zoning.utils.compute_zone_values` - if :func:`mef_agri.data.interface.Interface.data_types` is None
            * else a dictionary for each zone with 

                * keys being the data-type names/ids
                * values are the outputs of :func:`mef_agri.evaluation.zoning.utils.compute_zone_values`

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

        # initialize the zone-model which will be used for all zones in 
        # self.set_up()
        if isclass(zmodel):
            self._defzm = zmodel()
        else:
            self._defzm = zmodel.__class__()

        ########################################################################
        # create general evaluation information
        for zcont in self._zinfos.itertuples():
            self._ins_cmds.append(
                self._edb.schema.table_evals.sql_insert(
                    eid=getattr(zcont, 'eid'),
                    zid=getattr(zcont, 'zid'), 
                    epoch_start=self._zoning.valid_from.isoformat(),
                    epoch_end=self._zoning.valid_until.isoformat(),
                    zone_model=self._defzm.__class__.__name__,
                    zone_model_module=self._defzm.__class__.__module__,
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

                    extend_defzm = True
                    for zcont in self._zinfos.itertuples():
                        for i in range(len(sowinfo['mids'])):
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
                            if not extend_defzm:
                                continue

                            cmobj:Model = sowinfo['cmodels'][i](
                                model_name=sowinfo['mids'][i]
                            )
                            cmobj.model_tree.extra_infos = {
                                'sowing_date': sowinfo['epoch'],
                                'harvest_date': epoch,
                                'crop': sowinfo['crops'][i],
                                'cultivar': sowinfo['cultivars'][i]
                            }
                            self._defzm.model_tree.connnect(cmobj.model_tree)
                            extend_defzm = False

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
        dids_avlbl = self._prj.project.queries.interfaces()[
            self._prj.project.schema.COLS.TDS.DID
        ].values.tolist()
        
        self._defzm.model_tree.iterate_connected_trees = True
        self._defzm.model_tree.iteration_start = None
        self._defzm.model_tree.iteration_direction = \
            self._defzm.model_tree.IDIR_DOWN
        self._defzm.model_tree.iteration_order = self._defzm.model_tree.IORDER_H
        for model in self._defzm.model_tree:
            if model.interface_module is None:
                continue
            
            # find interfaces (i.e. child classes of `Interface`) in the 
            # provided module
            ifm = import_module(model.interface_module)
            for cont in ifm.__dict__.values():
                if not isclass(cont):
                    continue
                bases = self._find_bases(cont, [])
                if not (Interface in bases):
                    continue
                if (
                    (TaskInterface in bases) or 
                    (cont.get_data_source_id() in dids_avlbl)
                ):
                    if not (model.model_id in self._mdlifs.keys()):
                        self._mdlifs[model.model_id] = []
                    self._mdlifs[model.model_id].append(cont)

    def set_up(self, ifsel:dict|None=None):
        """
        ``ifsel`` contains the interfaces which should be used for the models 
        in :func:`model_interfaces`.
        I.e. the model-ids/keys in ``ifsel`` and :func:`model_interfaces` have 
        to match!
        if ``ifsel = None``, the first available interface in 
        :func:`model_interfaces` will be used to derive input qunatities for the 
        corresponding model.

        :param ifsel: selected interfaces for models, defaults to None
        :type ifsel: dict, optional
        """
        from ..models.interfaces import Interface, TaskInterface
        from ..models.base import Quantities as Q
        from .mdef import ModelTreeDefinition

        ########################################################################
        # create ifsel from model_interfaces if not provided
        if ifsel is None:
            ifsel = {}
            for key, ifs in self.model_interfaces.items():
                ifsel[key] = ifs[0]

        mdef = ModelTreeDefinition(
            deepcopy(self._defzm.model_tree), self._iepoch
        )
        self._zinfos['mdef'] = [
            deepcopy(mdef) for i in range(len(self._zinfos))
        ]

        for zid in self._zinfos['zid'].values:
            zix = self._zinfos['zid'] == zid
            mdef:ModelTreeDefinition = self._zinfos.loc[zix, 'mdef'].values[0]
            zname = self._zinfos.loc[zix, 'zone_name'].values[0]
            for model in self._defzm.model_tree:
                if not (model.defaults_module is None):
                    defp = getattr(
                        import_module(model.defaults_module), 
                        model.DEFPARAMS
                    )
                    iep = self._iepoch
                    if ('crop' in model.model_tree.extra_infos.keys()):
                        defp = defp[model.model_tree.extra_infos['crop']]
                        iep = model.model_tree.extra_infos['sowing_date']
                    mdef = self._set_defaults(mdef, model, Q.PARAM, defp, iep)

                    inis = getattr(
                        import_module(model.defaults_module),
                        model.INITSTATES
                    )
                    mdef = self._set_defaults(mdef, model, Q.STATE, inis, iep)

                    # TODO consider parameter-functions

                if model.model_id in ifsel.keys():
                    ############################################################
                    # get interface instance
                    ifcls = ifsel[model.model_id]
                    if not isclass(ifcls):
                        ifcls = ifcls.__class__

                    ############################################################
                    # zone values for data-source (if not already done)
                    if not ifcls.get_data_source_id() in self.zoned_data.keys():
                        self._zone_data(ifcls.get_data_source_id())

                    ############################################################
                    # process the interface and zoned-data per zone
                    bases = self._find_bases(ifcls, [])
                    intf:Interface = ifcls(model.model_id)
                    data = deepcopy(self._zdata[intf.data_source_id])
                    for epoch, edata in self._zdata[intf.data_source_id].items():
                        if (TaskInterface in bases):
                            zdata = edata['numvals'][zname]
                            data[epoch]['numvals'] = zdata
                        else:
                            zdata = edata[zname]
                            data[epoch] = zdata
                    mdef = intf.process_data(data, mdef)

            self._zinfos.loc[zix, 'mdef'] = mdef

    def _set_defaults(self, mdef, model, qtype, defs, epoch):
        for qname, qinfo in defs.items():
            qdef = mdef.MQDefinition(
                model.model_id, qtype, qname, ...  # TODO get unit from model
            )
            qdef.epochs = epoch
            qdef.values = qinfo['value']
            qdef.distributions = qinfo['distr']
            mdef[qdef.mdef_key] = qdef
        return mdef

    def _zone_data(self, did:str):
        from .zoning.utils import compute_zone_values

        data = self._prj.project.get_data(
            self._zoning.valid_from, self._zoning.valid_until, 
            dids=did, fields=self._field
        )[did][self._field]
        
        ifdata = self._prj.project.interfaces[did]
        self._zdata[did] = {}
        if ifdata.static_data and (ifdata.data_types is None):
            self._zdata[did][self._iepoch] = compute_zone_values(
                data, self._zoning, method=ifdata.zoning_value_method
            )
        elif ifdata.static_data and isinstance(ifdata.data_types, list):
            self._zone_dtype_data(
                did, self._iepoch, data, ifdata.zoning_value_method
            )
        elif not ifdata.static_data and (ifdata.data_types is None):
            for epoch, edata in data.items():
                self._zdata[did][epoch] = compute_zone_values(
                    edata, self._zoning, method=ifdata.zoning_value_method
                )
        else:
            for epoch, edata in data.items():
                self._zone_dtype_data(
                    did, epoch, edata, ifdata.zoning_value_method
                )

    def _zone_dtype_data(self, did:str, epoch:str, data:dict, zmeth:str):
        from ..evaluation.zoning.utils import compute_zone_values

        self._zdata[did][epoch] = None
        for dtype, dtdata in data.items():
            zdata_dt = compute_zone_values(dtdata, self._zoning, method=zmeth)
            if self._zdata[did][epoch] is None:
                self._zdata[did][epoch] = dict(zip(
                    zdata_dt.keys(), 
                    [{} for i in range(len(zdata_dt.keys()))]
                ))
            for zname, zdata in zdata_dt.items():
                self._zdata[did][epoch][zname][dtype] = zdata

    def _find_bases(self, cls, bases:list) -> list:
        for base in cls.__bases__:
            bases.append(base)
            bases = self._find_bases(base, bases)
        return bases
