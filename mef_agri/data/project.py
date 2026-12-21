import os
import shutil
from pandas import DataFrame
from geopandas import GeoDataFrame
from copy import deepcopy
from multiprocessing import cpu_count
from importlib import import_module
from inspect import isclass
from datetime import date, timedelta

from .interface import Interface
from .utils import (
    daterange_consider_existing_dates, merge_dateranges
)
from ..utils.gpkg import Geopackage, SQLTable, GeometryType, ForeignKey


class DBSchema(object):
    class COLS:
        class TDS:
            DID = 'did'
            IFNAME = 'intf_name'
            IFMODULE = 'intf_module'
        class TF:
            FNAME = 'field_name'
            GEOM = SQLTable.GEOM_COL_NAME
            FID = SQLTable.ID_COL_NAME
        class TDA:
            DID = 'did'
            FIELD = 'field'
            TSTART = 'tstart'
            TSTOP = 'tstop'
        class TDE:
            DID = 'did'
            FIELD = 'field'
            EPOCH = 'epoch'

    def __init__(self):
        self._tds = SQLTable()
        self._tds.name = 'data_sources'
        self._tds.columns = {
            self.COLS.TDS.DID: 'TEXT',
            self.COLS.TDS.IFNAME: 'TEXT',
            self.COLS.TDS.IFMODULE: 'TEXT'
        }
        self._tds.primary_key = [self.COLS.TDS.DID]

        self._tf = SQLTable()
        self._tf.name = 'fields'
        self._tf.columns = {
            self.COLS.TF.FNAME: 'TEXT'
        }
        self._tf.geom = GeometryType.POLYGON
        self._tf.unique_cols = [self.COLS.TF.FNAME]

        self._tda = SQLTable()
        self._tda.name = 'data_available'
        self._tda.columns = {
            self.COLS.TDA.DID: 'TEXT',
            self.COLS.TDA.FIELD: 'TEXT',
            self.COLS.TDA.TSTART: 'CHAR(12)',
            self.COLS.TDA.TSTOP: 'CHAR(12)'
        }
        self._tda.primary_key = [
            self.COLS.TDA.DID, self.COLS.TDA.FIELD, self.COLS.TDA.TSTART
        ]
        fk_ds = ForeignKey()
        fk_ds.fkey_columns = ['did']
        fk_ds.ftable = self.table_data_sources.name
        fk_ds.ftable_columns = self.table_data_sources.primary_key
        fk_ds.on_delete = 'CASCADE'
        fk_ds.on_update = 'CASCADE'
        fk_fld = ForeignKey()
        fk_fld.fkey_columns = ['field']
        fk_fld.ftable = self.table_fields.name
        fk_fld.ftable_columns = self.table_fields.unique_cols
        fk_fld.on_delete = 'CASCADE'
        fk_fld.on_update = 'CASCADE'
        self._tda.foreign_keys = [deepcopy(fk_ds), deepcopy(fk_fld)]

        self._tde = SQLTable()
        self._tde.name = 'data_epochs'
        self._tde.columns = {
            self.COLS.TDE.DID: 'TEXT',
            self.COLS.TDE.FIELD: 'TEXT',
            self.COLS.TDE.EPOCH: 'CHAR(12)'
        }
        self._tde.primary_key = [
            self.COLS.TDE.DID, self.COLS.TDE.FIELD, self.COLS.TDE.EPOCH
        ]
        self._tde.foreign_keys = [deepcopy(fk_ds), deepcopy(fk_fld)]

    @property
    def table_data_sources(self) -> SQLTable:
        return self._tds

    @property
    def table_fields(self) -> SQLTable:
        return self._tf

    @property
    def table_data_available(self) -> SQLTable:
        return self._tda

    @property
    def table_data_epochs(self) -> SQLTable:
        return self._tde


class DBQueries(object):
    def __init__(self, db:ProjectData):
        self._db:ProjectData = db

    def interfaces(self) -> DataFrame:
        sql = f'SELECT * FROM {self._db.schema.table_data_sources.name};'
        return self._db.query(sql)

    def date_ranges_by_did_field(self, did:str, field:str) -> DataFrame:
        dbs, ctda = self._db.schema, self._db.schema.COLS.TDA
        sql = f'SELECT {ctda.TSTART}, {ctda.TSTOP} FROM '
        sql += f'{dbs.table_data_available.name} WHERE '
        sql += f'{ctda.DID} == \'{did}\' AND {ctda.FIELD} == \'{field}\';'
        return self._db.query(sql)

    def epochs_filtered_by_did_field(
        self, did:str, field:str, tstart:str|date, tstop:str|date
    ) -> DataFrame:
        dbs, ctde = self._db.schema, self._db.schema.COLS.TDE
        if isinstance(tstart, date):
            tstart = tstart.isoformat()
        if isinstance(tstop, date):
            tstop = tstop.isoformat()
        sql = f'SELECT {ctde.EPOCH} FROM {dbs.table_data_epochs.name} WHERE '
        sql += f'{ctde.DID} == \'{did}\' AND {ctde.FIELD} == \'{field}\' AND '
        sql += f'date({ctde.EPOCH}) >= date({tstart}) AND '
        sql += f'date({ctde.EPOCH}) <= date({tstop});'
        return self._db.query(sql)

    def delfrom_data_available_by_did_field(
        self, did:str, field:str, sql:bool=False
    ) -> None|str:
        ctda = self._db.schema.COLS.TDA
        sql = f'DELETE FROM {self._db.schema.table_data_available.name} WHERE '
        sql += f'{ctda.DID} == \'{did}\' AND {ctda.FIELD} == \'{field}\';'
        if sql:
            return sql
        self._db.execute(sql)

    def delfrom_fields_by_fname(
        self, field_name:str, sql:bool=False
    ) -> None|str:
        sql = f'DELETE FROM {self._db.schema.table_fields.name} WHERE '
        sql += f'{self._db.schema.COLS.TF.FNAME} == \'{field_name}\';'
        if sql:
            return sql
        self._db.execute(sql)


class ProjectData(Geopackage):
    """
    This class represents the data (together with its administration and 
    structure) which is necessary to evaluate crop and soil models on 
    available fields (see :func:`fields`).
    Data interfaces :class:`mef_agri.data.interface.Interface`, have to be 
    registered with :func:`add_data_interface`, such that they can be used 
    in :func:`add_data` and :func:`get_data`.
    """
    DATA_DIRECTORY = 'data'
    

    def __init__(self, project_dir, gpkg_name):
        ddir = os.path.join(project_dir, self.DATA_DIRECTORY)
        if not os.path.exists(ddir):
            os.mkdir(ddir)

        super().__init__(project_dir, gpkg_name)
        self._dis:dict = None  # dictionary containing data-interface instances
        self._pdir:str = project_dir  # project directory
        self._flds:GeoDataFrame = None
        self._nprcs:int = max(cpu_count() // 2, 2)  # number of cores to use for tasks
        self._dbs:DBSchema = DBSchema()
        self._dbq:DBQueries = DBQueries(self)
        self.tables = {
            self._dbs.table_data_sources.name: self._dbs.table_data_sources,
            self._dbs.table_fields.name: self._dbs.table_fields,
            self._dbs.table_data_available.name: self._dbs.table_data_available,
            self._dbs.table_data_epochs.name: self._dbs.table_data_epochs
        }

        # variables representing state in add_data
        self._pfld:str = None
        self._pintf:str = None
        self._prgr:str = None
        self._aderr:str = None
        self._adsucc:bool = True

    @property
    def schema(self) -> DBSchema:
        return self._dbs

    @property
    def queries(self) -> DBQueries:
        return self._dbq

    @property
    def directory(self) -> str:
        """
        :return: project directory where the .gpkg file is located (absolute path)
        :rtype: str
        """
        return self._pdir

    @property
    def interfaces(self) -> dict[str, Interface]:
        """
        :return: data interface instances (see :class:`mef_agri.data.interface.Interface`) with keys being the corresponding data-source-id
        :rtype: dict
        """
        if self._dis is None:
            self._dis = {}
            dis = self.queries.interfaces()
            for tpl in dis.itertuples():
                di = getattr(import_module(tpl.intf_module), tpl.intf_name)()
                if self.n_processes is not None:
                    di.n_processes = self.n_processes
                di.project_directory = self.directory
                di.project_ref = self
                self._dis[tpl.did] = di
        return self._dis
    
    @property
    def fields(self) -> GeoDataFrame:
        """
        :return: fields available in .gpkg file of the project
        :rtype: geopandas.GeoDataFrame
        """
        if self._flds is None:
            self._flds = self.query_gdf(self.schema.table_fields.name)
        return self._flds
    
    @property
    def n_processes(self) -> int:
        """
        Settable

        Default value: half the number of ``multiprocessing.cpu_count()`` but at least 2

        :return: number of processes which should be used to execute functions decorated with ``Interface.add_data_task``
        :rtype: int
        """
        return self._nprcs
    
    @n_processes.setter
    def n_processes(self, value):
        self._nprcs = value
        self._pids = None
    
    ############################################################################
    # output properties
    @property
    def processed_field(self) -> str:
        """
        :return: currently processed field in :func:`add_data`
        :rtype: str
        """
        return self._pfld
    
    @processed_field.setter
    def processed_field(self, fname):
        self._pfld = fname

    @property
    def processed_interface(self) -> str:
        """
        :return: currently processed data-interface in :func:`add_data`
        :rtype: str
        """
        return self._pintf
    
    @processed_interface.setter
    def processed_interface(self, iname):
        self._pintf = iname

    @property
    def progress(self) -> str:
        """
        :return: current progress in the currently processed data-inteface in :func:`add_data`
        :rtype: str
        """
        return self._prgr
    
    @progress.setter
    def progress(self, pstate):
        self._prgr = pstate

    @property
    def add_data_error(self) -> str:
        """
        :return: error within currently processed field and data-interface
        :rtype: str
        """
        return self._aderr
    
    @add_data_error.setter
    def add_data_error(self, err):
        self._aderr = err

    @property
    def add_data_success(self) -> bool:
        """
        :return: flag indicating that processing has been succesfull for current field and data-interface
        :rtype: bool
        """
        return self._adsucs
    
    @add_data_success.setter
    def add_data_success(self, succ):
        self._adsucc = succ

    ############################################################################
    # METHODS
    def add_data_interface(self, data_intf:Interface) -> None:
        """
        Method to add a :class:`mef_agri.data.interface.Interface` to the 
        project.

        :param data_intf: the desired :class:`mef_agri.data.interface.Interface`-subclass
        :type data_intf: class or instance
        """
        # intialize data interface if necessary and set project and save paths
        if isclass(data_intf):
            data_intf = data_intf()

        # check if data interface already has been added
        if data_intf.data_source_id in list(self.interfaces.keys()):
            return
        
        # create folder within the data folder for the 
        dpath = os.path.join(
            self._pdir, self.DATA_DIRECTORY, data_intf.data_source_id
        )
        if not os.path.exists(dpath):
            os.mkdir(dpath)

        # add data interface to the dict containing all interfaces of the prj
        self._dis[data_intf.data_source_id] = data_intf

        # insert data interface information to the project database
        self.execute(self.schema.table_data_sources.sql_insert(
            did=data_intf.data_source_id,
            intf_name=data_intf.__class__.__name__,
            intf_module=data_intf.__class__.__module__
        ))

    def add_data(
            self, tstart:date, tstop:date, dids=None, fields=None,
            nprcs:int=None
        ) -> None:
        """
        Method which requests/downloads data from corresponding data-sources and 
        saves them locally as GeoTIFF files in the project folder structure. 

        If ``dids`` is not provided, all data-sources will be considered.

        If ``fields`` is not provided, all fields will be considered.

        :param tstart: start epoch of the requested data
        :type tstart: datetime.date
        :param tstop: last epoch of the requested data
        :type tstop: datetime.date
        :param dids: data-source-ids available in the corresponding data-interface, defaults to None
        :type dids: list[str] or str, optional
        :param fields: name of the fields, defaults to None
        :type fields: list[str] or str, optional
        :param nprcs: number processes to be used by the interfaces, defaults to None
        :type nprcs: int, optional
        """
        # prepare dids and 
        dids = self._prepare_list(dids, list(self.interfaces.keys()))
        fields = self._prepare_list(
            fields, self.fields[self.schema.COLS.TF.FNAME].values.tolist()
        )
        
        # get data from interfaces
        from .interface import Interface
        for did in dids:
            di:Interface = self._dis[did]
            if nprcs is not None:
                di.n_processes = nprcs
            di.connect_project_progress(self)
            dspath = os.path.join(
                self._pdir, self.DATA_DIRECTORY, di.data_source_id
            )
            for field in fields:
                self.processed_interface = did
                self.processed_field = field
                try:
                    self._process_intf_field(
                        did, di, field, dspath, tstart, tstop
                    )
                    self.add_data_success = True
                    self.add_data_error = 'no error'
                except Exception as exc:
                    self.add_data_success = False
                    self.add_data_error = str(exc)
                    errmsg = '(project.py) error at interface `{}` '
                    errmsg += 'and field `{}`: {} - {}'
                    print(errmsg.format(did, field, type(exc).__name__, exc))

    def _process_intf_field(self, did, di, field, dspath, tstart, tstop):
        # prepare paths
        fpath = os.path.join(dspath, field)
        if not os.path.exists(os.path.join(self._pdir, fpath)):
            os.mkdir(os.path.join(self._pdir, fpath))

        # prepare geometry stuff
        aoi = self.fields[
            self.fields[self.schema.COLS.TF.FNAME] == field
        ]

        ret = self.queries.date_ranges_by_did_field(did, field)
        # process static data
        if di.static_data:
            if len(ret) > 0:
                return
            print('(project.py) execution of ' + did)
            di.prj_add_data(fpath, aoi)

            self.execute(
                self.schema.table_data_available.sql_insert(**{
                    self.schema.COLS.TDA.DID: did,
                    self.schema.COLS.TDA.FIELD: field
                })
            )
            self.execute(
                self.schema.table_data_epochs.sql_insert(**{
                    self.schema.COLS.TDE.DID: did,
                    self.schema.COLS.TDE.FIELD: field,
                    self.schema.COLS.TDE.EPOCH: date.today().isoformat()
                })
            )
            return

        # prepare timeranges for requesting dynamic data
        trngs = []
        for tpl in ret.itertuples():
            trngs.append([
                date.fromisoformat(tpl.tstart), 
                date.fromisoformat(tpl.tstop)
            ])
        trngs_requ = daterange_consider_existing_dates(
            [tstart, tstop], trngs
        )

        # process data interfaces
        epochs_new = []
        for trng in trngs_requ:
            try:
                print('(project.py) execution of ' + did)
                epochs_new += di.prj_add_data(fpath, aoi, trng)
            except Exception as exc:
                print('(project.py) error in timerange {}-{}: {} - {}'.format(
                    trng[0], trng[1], type(exc).__name__, exc
                ))
                break

        # ensure, that `epochs_new` consists datetime.date elements
        for ix in range(len(epochs_new)):
            if not isinstance(epochs_new[ix], (str, date)):
                msg = 'Returned epochs from interface `{}` are not of type '
                msg += '`str` (iso-formatted date) or `datetime.date`!'
                raise ValueError(msg.format(did))
            if isinstance(epochs_new[ix], str):
                epochs_new[ix] = date.fromisoformat(epochs_new[ix])

        # check if saved data and epochs_new are consistent
        # create sql-commands for .gpkg
        oneday = timedelta(days=1)
        epochs_all, trngs_new, do_ins_deps = [], [], False
        for trng in trngs_requ:
            day = trng[0]
            epochs = []
            while day <= trng[1]:
                epdir = os.path.join(fpath, day.isoformat())
                c1 = os.path.isdir(epdir)
                c2 = day in epochs_new
                if c1:
                    if c2:
                        do_ins_deps = True
                        epochs.append(day)
                    else:
                        shutil.rmtree(epdir)
                day += oneday
            if epochs:
                trngs_new.append([epochs[0], epochs[-1]])
                epochs_all += epochs

        # write epochs with available data to .gpkg
        if do_ins_deps:
            ctde = self.schema.COLS.TDE
            self.execute(self.schema.table_data_epochs.sql_insert(**{
                ctde.DID: [did for i in range(len(epochs_all))],
                ctde.FIELD: [field for i in range(len(epochs_all))],
                ctde.EPOCH: [epoch.isoformat() for epoch in epochs_all]
            }))

        # update timeranges and write them to .gpkg
        trngs_new = merge_dateranges(trngs + trngs_new)
        cdel = self.queries.delfrom_data_available_by_did_field(
            did, field, sql=True
        )
        self.execute_pending(cdel)
        try:
            ctda = self.schema.COLS.TDA
            self.execute_pending(self.schema.table_data_available.sql_insert(**{
                ctda.DID: [did for i in range(len(trngs_new))],
                ctda.FIELD: [field for i in range(len(trngs_new))],
                ctda.TSTART: [trng[0].isoformat() for trng in trngs_new],
                ctda.TSTOP: [trng[1].isoformat() for trng in trngs_new]
            }))
            self.commit_pending()
        except:
            self.rollback_pending()

    def get_data(self, tstart:date, tstop:date=None, dids=None, fields=None):
        """
        Get data from project. 
        The returned dictionary exhibits the same structure as the 
        folders in ``Project.DATA_DIRECTORY``.
        Available data is loaded by calling the classmethod 
        :func:`mef_agri.utils.raster.GeoRaster.from_directory` from the class 
        specified with 
        :func:`mef_agri.data.interface.Interface.georaster_class`.

        :param tstart: first epoch for which data should be provided
        :type tstart: datetime.date
        :param tstop: last epoch for which data should be provided, defaults to None
        :type tstop: datetime.date, optional
        :param dids: defining data interfaces for which data should be provided (:func:`mef_agri.data.interface.Interface.data_source_id`), defaults to None
        :type dids: list[str] | str, optional
        :param fields: defining fields for which data should be provided, defaults to None
        :type fields: list[str] | str, optional
        :return: dictionary with georasters
        :rtype: dict
        """
        dids = self._prepare_list(dids, list(self.interfaces.keys()))
        fields = self._prepare_list(
            fields, self.fields[self.schema.COLS.TF.FNAME].values.tolist()
        )
        if tstop is None:
            tstop = deepcopy(tstart)
        ret = {}
        for did in dids:
            di:Interface = self._dis[did]
            ret[did] = {}
            for field in fields:
                ret[did][field] = {}
                fdir = os.path.join(
                    self._pdir, self.DATA_DIRECTORY, di.data_source_id, field
                )
                if di.static_data:
                    if di.data_types is None:
                        ret[did][field] = di.georaster_class.from_directory(
                            fdir
                        )
                    else:
                        ret[did][field] = {}
                        for dtype in di.data_types:
                            ret[did][field][dtype] = \
                                di.georaster_class.from_directory(
                                    os.path.join(fdir, dtype)
                                )
                    continue

                epochs = self.queries.epochs_filtered_by_did_field(
                    did, field, tstart, tstop
                )
                for ep in epochs[self.schema.COLS.TDE.EPOCH].values.tolist():
                    ddir = os.path.join(fdir, ep)
                    if di.data_types is None:
                        ret[did][field][ep] = di.georaster_class.from_directory(
                            ddir
                        )
                    else:
                        ret[did][field][ep] = {}
                        for dtype in di.data_types:
                            ret[did][field][ep][dtype] = \
                                di.georaster_class.from_directory(
                                    os.path.join(ddir, dtype)
                                )
        return ret

    ############################################################################
    # static/private methods                
    @staticmethod
    def _prepare_list(provided:list[str] | str | None, all_values:list[str]):
            if provided is None:
                return all_values
            elif isinstance(provided, str):
                return [provided]
            else:
                return provided

