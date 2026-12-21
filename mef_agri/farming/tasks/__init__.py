import datetime
import numpy as np
import json
import os
from geopandas import GeoDataFrame
from importlib import import_module
from shutil import rmtree

from ...utils.raster import GeoRaster, bbox_from_gdf
from ...utils.misc import PixelUnits, check_date, check_time
from ...data.project import ProjectData, DBSchema as DBS, DBQueries as DBQ


class ProjectTasksExtension(object):
    """
    Class which extends :class:`mef_agri.data.project.ProjectData` to add and 
    get tasks-data.
    """
    TASK_DIRECTORY = 'tasks'
    TASK_TABLE = 'tasks'
    CULT_TABLE = 'cultivars'
    FERT_TABLE = 'fertilizers'

    def __init__(self, prj:ProjectData):
        """
        :param prj: instande of project-data(base)
        :type prj: mef_agri.data.project.ProjectData
        """
        self._prj:ProjectData = prj
        self._tdir = os.path.join(prj.directory, self.TASK_DIRECTORY)
        if not os.path.exists(self._tdir):
            os.mkdir(self._tdir)

    @property
    def project(self) -> ProjectData:
        """
        :return: instance of project-data
        :rtype: ProjectData
        """
        return self._prj

    def save_task(self, field_name:str, task:Task) -> None:
        """
        Save a task in the project directory

        :param field_name: name of the field
        :type field_name: str
        :param task: task object
        :type task: Task
        :raises ValueError: if task data is already available for provided ``field_name`` and ``task.date_begin``
        """
        fdir = os.path.join(self._tdir, field_name)
        if not os.path.exists(fdir):
            os.mkdir(fdir)
        
        dstr = task.date_begin.isoformat()
        ddir = os.path.join(fdir, dstr)
        if not os.path.exists(ddir):
            os.mkdir(ddir)

        tname = task.__class__.__name__
        sdir = os.path.join(ddir, tname)
        if os.path.exists(sdir):
            msg = f'A `{tname}`-task is already available for field '
            msg += f'`{field_name}` at `{dstr}`!'
            raise ValueError(msg)
        
        os.mkdir(sdir)
        if not task.set_up:
            task.layer_index = 0
            field = self._prj.fields[
                self._prj.fields[DBS.COLS.TF.FNAME] == field_name
            ]
            task.set_up_task(field)
        task.save_geotiff(sdir)

    def get_tasks(
            self, fields:str|list[str]|None=None,
            tstart:datetime.date|str|None=None, 
            tstop:datetime.date|str|None=None
        ) -> dict:
        """
        Get tasks from the project.
        The returned dictionary exhibits the same structure as the 
        ``ProjectTasksExtension.TASK_DIRECTORY`` folder.
        Available tasks are loaded by using 
        :func:`mef_agri.farming.tasks.Task.from_directory`.

        :param fields: fields for which tasks should be returned, defaults to None
        :type fields: str | list[str] | None, optional
        :param tstart: first date for available tasks, defaults to None
        :type tstart: datetime.date | str | None, optional
        :param tstop: last date for available tasks, defaults to None
        :type tstop: datetime.date | str | None, optional
        :return: dictionary with tasks/georasters
        :rtype: dict
        """
        fields = self._prj._prepare_list(
            fields, 
            self._prj.fields[DBS.COLS.TF.FNAME].values.tolist()
        )
        if isinstance(tstart, datetime.date):
            tstart = tstart.isoformat()
        if isinstance(tstop, datetime.date):
            tstop = tstop.isoformat()

        ret = {}
        dbi = DBIntegration(self.TASK_TABLE)
        for field in fields:
            ret[field] = {}
            fdir = os.path.join(self._prj.directory, self.TASK_DIRECTORY, field)
            tasks = self._prj.query(
                dbi.sql_query(field, tstart=tstart, tstop=tstop)
            )
            for task in tasks.itertuples():
                if not task.epoch in ret[field].keys():
                    ret[field][task.epoch] = {}
                tdir = os.path.join(fdir, task.epoch, task.task)
                ret[field][task.epoch][task.task] = Task.from_directory(tdir)

        return ret

    def delete_task(self, field_name:str, task:Task=None):
        dbi = DBIntegration(self.TASK_TABLE)
        try:
            self._prj.execute_pending(dbi.sql_delete(task, field_name))
        except Exception as exc:
            msg = f'{task.task_name}-task on {task.date_begin.isoformat()} '
            msg += f'could not be deleted for field `{field_name}` from '
            msg += f'database due to the following exception\n\n{exc}'
            raise ValueError(msg)
        try:
            sdir = os.path.join(
                self._tdir, field_name, task.date_begin.isoformat(), 
                task.task_name
            )
            rmtree(sdir)
            self._prj.commit_pending()
        except Exception as exc:
            self._prj.rollback_pending()
            msg = f'{task.task_name}-task on {task.date_begin.isoformat()} '
            msg += f'could not be deleted for field `{field_name}` from '
            msg += f'folder structure due to the following exception\n\n{exc}'
            raise ValueError(msg)


class DBIntegration(object):
    """
    Class which provides sql-commands to integrate a table into a database 
    containing tasks-information.
    """
    COL_FIELD = 'field'
    COL_EPOCH = 'epoch'
    COL_TNAME = 'task'

    def __init__(self, table_name:str):
        """
        :param table_name: name of the table
        :type table_name: str
        """
        self._tname:str = table_name

    @property
    def table_name(self) -> str:
        """
        :return: name of the db-table containing information about tasks
        :rtype: str
        """
        return self._tname

    @property
    def sql_table_exists(self) -> str:
        """
        :return: name of the tasks-table in the database, if it exists
        :rtype: str
        """
        sql = 'SELECT name FROM sqlite_master WHERE type=\'table\' AND '
        sql += f'name=\'{self._tname}\';'
        return sql

    @property
    def sql_create(self) -> str:
        """
        :return: sql-command to create the tasks-table
        :rtype: str
        """
        sql = f'CREATE TABLE {self._tname} ({self.COL_FIELD} TEXT, '
        sql += f'{self.COL_EPOCH} TEXT, {self.COL_TNAME} TEXT, PRIMARY KEY '
        sql += f'({self.COL_FIELD}, {self.COL_EPOCH}, {self.COL_TNAME}));'
        return sql
    
    def sql_insert(self, task:Task, field:str) -> str:
        """
        Returns the sql-command to insert a task into the tasks-table

        :param task: task-object
        :type task: mef_agri.farming.tasks.Task
        :param field: name of the field
        :type field: str
        :return: sql-command
        :rtype: str
        """
        sql = f'INSERT INTO {self._tname} '
        sql += f'({self.COL_FIELD}, {self.COL_EPOCH}, {self.COL_TNAME}) VALUES '
        sql += self.sql_insert_tuple(task, field) + ';'
        return sql

    def sql_delete(self, task:Task, field:str) -> str:
        sql = f'DELETE FROM {self._tname} WHERE {self.COL_FIELD}=\'{field}\' '
        sql += f'AND {self.COL_EPOCH}=\'{task.date_begin.isoformat()}\' AND '
        sql += f'{self.COL_TNAME}=\'{task.task_name}\';'
        return sql

    def sql_query(
            self, field:str, tstart:str|None=None, tstop:str|None=None
        ) -> str:
        """
        Generate sql-command to query tasks for a specified field.

        :param field: name of the field
        :type field: str
        :param tstart: iso-formatted date-string, defaults to None
        :type tstart: str | None, optional
        :param tstop: iso-formatted date-string, defaults to None
        :type tstop: str | None, optional
        :return: sql-SELECT-command
        :rtype: str
        """
        sql = f'SELECT * FROM {self._tname} WHERE '
        sql += f'{self.COL_FIELD}=\'{field}\' '
        if tstart is not None:
            sql += f'AND date({self.COL_EPOCH}) >= date(\'{tstart}\') '
        if tstop is not None:
            sql += f'AND date({self.COL_EPOCH}) <= date(\'{tstop}\') '
        sql += f'ORDER BY {self.COL_EPOCH} ASC;'
        return sql
    
    def sql_insert_tuple(self, task:Task, field:str) -> str:
        """
        Returns a string containing a sql-valid tuple to be inserted into the 
        tasks-table.

        :param task: task object
        :type task: mef_agri.farming.tasks.Task
        :param field: name of the field
        :type field: str
        :return: string containing the tuple
        :rtype: str
        """
        sql = f'(\'{field}\', \'{task.date_begin.isoformat()}\', '
        sql += f'\'{task.__class__.__name__}\')'
        return sql


################################################################################
# APPLICATION
################################################################################
class Application(object):
    """
    This class represents applications which are part of a :class:`Task`. 
    The reason for splitting applications from tasks is, that in some cases more 
    than one application is performed within one task (e.g. application of two 
    types of fertilizers, two crop protection products or combined sowing and 
    rotary row).

    An application is composed of numeric values :class:`NumericValue` (e.g. 
    amount of sown seeds in [kg/ha]) and descriptive values 
    :class:`DescriptiveValue` (e.g. names of sown crop and cultivar).
    """
    ##########################   NESTED-CLASSES   ##############################
    class NumericValue(object):
        def __init__(self):
            self._name:str = None
            self._val:float | np.ndarray = None
            self._unit:str = None
            self._uv:list[str] = None
            self._descr:str = None
            self._ores:float = None
            self._epsg:int = None
            self._bbox:tuple = None

        @property
        def name(self) -> str:
            """
            settable

            :return: name of the numeric application value
            :rtype: str
            """
            return self._name
        
        @name.setter
        def name(self, name):
            self._name = name

        @property
        def description(self) -> str:
            """
            settable
            
            :return: description of the numeric value
            :rtype: str
            """
            if self._descr is None:
                return self.name
            else:
                return self._descr
        
        @description.setter
        def description(self, descr):
            self._descr = descr

        @property
        def valid_units(self) -> list[str]:
            """
            settable
            
            :return: valid values for :func:`unit`
            :rtype: list[str]
            """
            return self._uv
        
        @valid_units.setter
        def valid_units(self, valunits):
            self._uv = valunits
        
        @property
        def unit(self) -> str:
            """
            settable
            
            :return: unit of the application value (see :class:`mef_agri.models.utils.__UNITS__`)
            :rtype: str
            """
            return self._unit
        
        @unit.setter
        def unit(self, unit):
            if self.valid_units is not None:
                if not unit in self.valid_units:
                    msg = 'Unit has to be one of the following values: '
                    msg += ', '.join(self.valid_units)
                    raise ValueError(msg)
            self._unit = unit
    
        @property
        def value(self) -> float | np.ndarray:
            """
            settable
            
            :return: application value itself (numeric value if uniform application, numpy.ndarray if application map)
            :rtype: float | numpy.ndarray
            """
            return self._val
        
        @value.setter
        def value(self, value):
            if isinstance(value, (int, float)):
                self._val = float(value)
            elif isinstance(value, np.ndarray):
                self._val = value
            else:
                msg = '`value` has to be a numeric value (i.e. uniform '
                msg += 'application) or a `numpy.ndarray` representing an '
                msg += 'application map!'
                raise ValueError(msg)

        @property
        def obj_resolution(self) -> float:
            """
            settable
            
            :return: object resolution (i.e pixel dimension) in [m] if :func:`value` is a numpy.ndarray (otherwise ``None``)
            :rtype: float
            """
            return self._ores

        @obj_resolution.setter
        def obj_resolution(self, val):
            self._ores = val

        @property
        def crs(self) -> int:
            """
            settable

            :return: epsg-code of crs if :func:`value` is a numpy.ndarray (otherwise ``None``)
            :rtype: int
            """
            return self._epsg

        @crs.setter
        def crs(self, val):
            self._epsg = val

        @property
        def bbox(self) -> tuple:
            """
            settable

            :return: bounding-box (x_min, y_min, x_max, y_max), if :func:`value` is a numpy.ndarray (otherwise ``None``)
            :rtype: tuple
            """
            return self._bbox

        @bbox.setter
        def bbox(self, val):
            self._bbox = val

    class DescriptiveValue(object):
        def __init__(self):
            self._name:str = None
            self._value:str = None
            self._descr:str = None

        @property
        def name(self) -> str:
            """
            :return: name of the descriptive value of the application
            :rtype: str
            """
            return self._name

        @name.setter
        def name(self, name):
            self._name = name

        @property
        def description(self) -> str:
            """
            :return: detailed description of the descriptive value
            :rtype: str
            """
            if self._descr is None:
                return self.name
            else:
                return self._descr
        
        @description.setter
        def description(self, descr):
            self._descr = descr

        @property
        def value(self) -> str:
            """
            :return: descriptive value of the application (can be also provided as ``dict``, which will be serialized to a json-string)
            :rtype: str
            """
            return self._value
        
        @value.setter
        def value(self, val):
            if isinstance(val, dict):
                val = json.dumps(val)
            self._value = val

    #####################   Application-Class-stuff   ##########################
    def __init__(self):
        self._nvals:list = []
        self._nv_vn2pn:dict = {}
        self._nv_pn2vn:dict = {}
        self._dvals:list = []
        self._dv_vn2pn:dict = {}
        self._dv_pn2vn:dict = {}
        self._initialized:bool = False

    @property
    def name(self) -> str:
        """
        :return: name of the application
        :rtype: str
        """
        msg = '`name` of application has to be defined in child class!'
        raise NotImplementedError(msg)

    @property
    def numeric_values(self) -> list[NumericValue]:
        """
        :return: all properties being instances of :class:`NumericValue`
        :rtype: list[NumericValue]
        """
        if not self._initialized:
            self._init_appl()
        return self._nvals

    @property
    def descriptive_values(self) -> list[DescriptiveValue]:
        """
        :return: all properties being instances of :class:`DescriptiveValue`
        :rtype: list[DescriptiveValue]
        """
        if not self._initialized:
            self._init_appl()
        return self._dvals

    def get_property_name(self, value_name:str) -> str:
        """
        Method to get the name of the property representing either a numeric 
        or a descriptive value with the provided ``value_name``

        :param value_name: ``name`` property of numeric or descriptive value
        :type value_name: str
        :raises ValueError: if there is no numeric or descriptive value having the provided name
        :return: name of the property
        :rtype: str
        """
        if not self._initialized:
            self._init_appl()

        if value_name in self._nv_vn2pn.keys():
            return self._nv_vn2pn[value_name]
        elif value_name in self._dv_vn2pn.keys():
            return self._dv_vn2pn[value_name]
        else:
            msg = 'Provided value-name not present in `numeric_values` or '
            msg += '`descriptive_values`!'
            raise ValueError(msg)

    def get_value_name(self, property_name:str) -> str:
        """
        Method to get the name (i.e. value of the ``name`` attribute) of the 
        numeric or descriptive value represented by a property with the 
        provided ``property_name``.

        :param property_name: name of the property representing a numeric or descriptive value
        :type property_name: str
        :raises ValueError: if there is no property with the provided name representing numeric or descriptive value
        :return: name of the numeric or descriptive value
        :rtype: str
        """
        if not self._initialized:
            self._init_appl()
            
        if property_name in self._nv_pn2vn.keys():
            return self._nv_pn2vn[property_name]
        elif property_name in self._dv_pn2vn.keys():
            return self._dv_pn2vn[property_name]
        else:
            msg = 'Provided property-name does not represent a value in '
            msg += '`numeric_values` or `descriptive_values`!'
            raise ValueError(msg)
        
    def _init_appl(self) -> None:
        props = self.get_properties()
        for prop in props:
            attr = getattr(self, prop)
            if isinstance(attr, self.NumericValue):
                self._nvals.append(attr)
                self._nv_pn2vn[prop] = attr.name
                self._nv_vn2pn[attr.name] = prop
            elif isinstance(attr, self.DescriptiveValue):
                self._dvals.append(attr)
                self._dv_pn2vn[prop] = attr.name
                self._dv_vn2pn[attr.name] = prop
        self._initialized = True
        
    @staticmethod
    def map_from_file(self, fp:str) -> tuple[int, float, tuple, np.ndarray]:
        """
        Load application map from file

        :param fp: absolute path to the file
        :type fp: str
        :return: crs/epsg, object-resolution [m], bbox (x_min, y_min, x_max, y_max), application map itself (i.e. raster)
        :rtype: tuple[int, float, tuple, np.ndarray]
        """
        raise NotImplementedError()

    @classmethod
    def get_properties(cls) -> list:
        """
        Classmethod
        
        :return: names of all methods decorated with ``@property``
        :rtype: list
        """
        props = []
        def loop_cls(cls):
            if cls.__name__ == Application.__name__:
                return
            for key, val in vars(cls).items():
                if isinstance(val, property):
                    props.append(key)
            loop_cls(cls.__base__)
        loop_cls(cls)
        return props


################################################################################
# TASK
################################################################################
class Task(GeoRaster):
    """
    Basic class for agricultural tasks. In **mef_agri**, tasks are represented 
    as :class:`mef_agri.utils.raster.GeoRaster`, thus also enabling the usage of 
    application maps as input information for task data. 

    A task is composed of several applications :class:`Application` where the 
    corresponding numeric values :class:`Application.NumericValue` represent the 
    layers of the task/georaster where layer-ids are composed of the application 
    name and the name of the numeric value (i.e. the ``name`` attributes of 
    :class:`Application` and :class:`Application.NumericValue`).
    If there is more than one application value which is derived from an 
    application map, it is required, that these values exhibit the same 
    georeference (i.e. same raster-shape, bounding-box, object-resolution, 
    crs/epsg).

    The descriptive values :class:`Application.DescriptiveValue` are stored in 
    the metadata file of the georaster.
    """
    META_APPL_KEY = 'applications'
    META_APPL_NAME = 'application'
    META_APPL_MODULE = 'application_module'
    META_APPL_NVALS = 'numeric_values'
    META_APPL_NVALS_UNIT = 'unit'
    META_APPL_NVALS_LID = 'layer_id'
    META_APPL_NVALS_FROM = 'derived_from'
    META_APPL_DVALS = 'descriptive_values'
    META_APPL_DVALS_VALUE = 'value'
    LAYER_FROM_NUMVAL = 'from-numeric-value'
    LAYER_FROM_APPLMAP = 'from-application-map'

    def __init__(self):
        super().__init__()
        self._apps:list[Application] = []
        self._avshape:tuple = None
        self._avores:float = None
        self._avbbox:tuple = None
        self._avepsg:int = None
        self._set_up:bool = False
        self._meta['date_begin'] = None
        self._meta['date_end'] = None
        self._meta['time_begin'] = None
        self._meta['time_end'] = None
        self._meta['task_name'] = self.__class__.__name__
        self._meta['task_module'] = self.__module__

    @property
    def task_name(self) -> str:
        """
        :return: name of the class representing the task
        :rtype: str
        """
        return self._meta['task_name']
    
    @property
    def task_module(self) -> str:
        """
        :return: module containing class representing the task
        :rtype: str
        """
        return self._meta['task_module']

    @property
    def date_begin(self) -> datetime.date:
        """
        :return: date when task has been started
        :rtype: datetime.date
        """
        return datetime.date.fromisoformat(self._meta['date_begin'])
    
    @date_begin.setter
    def date_begin(self, val):
        self._meta['date_begin'] = self._check_date(val).isoformat()

    @property
    def time_begin(self) -> datetime.time:
        """
        :return: time when task has been started
        :rtype: datetime.time
        """
        return datetime.time.fromisoformat(self._meta['time_begin'])
    
    @time_begin.setter
    def time_begin(self, val):
        self._meta['time_begin'] = self._check_time(val).isoformat()

    @property
    def date_end(self) -> datetime.date:
        """
        :return: date when task has been finished
        :rtype: datetime.date
        """
        return datetime.date.fromisoformat(self._meta['date_end'])
    
    @date_end.setter
    def date_end(self, val):
        self._meta['date_end'] = self._check_date(val).isoformat()

    @property
    def time_end(self) -> datetime.time:
        """
        :return: time when task has been finished
        :rtype: datetime.time
        """
        return datetime.time.fromisoformat(self._meta['time_end'])
    
    @time_end.setter
    def time_end(self, val):
        self._meta['time_end'] = self._check_time(val).isoformat()

    @property
    def applications(self) -> list[Application]:
        """
        :return: applications which belong to the task (i.e. added with :func:`add_application`)
        :rtype: list[Application]
        """
        return self._apps

    @property
    def valid_applications(self) -> tuple | list:
        """
        :return: tuple/list of application classes which instances can be added to the current task
        :rtype: tuple | list
        """
        msg = '`valid_applications` have to be defined in child class!'
        raise NotImplementedError(msg)

    @property
    def set_up(self) -> bool:
        """
        :return: flag if task has already been set up (i.e. :func:`set_up_task` has already been called)
        :rtype: bool
        """
        return self._set_up

    def add_application(self, appl:Application):
        """
        Add an :class:`Application` to the task. 

        :param appl: application which should be added to a task
        :type appl: Application
        :raises ValueError: if ``appl`` is not in :func:`valid_applications` (defined in the child-class definition of :class:`Task`)
        :raises ValueError: if numeric values in ``appl`` which represent an application map have different shape
        """
        if not (appl.__class__ in self.valid_applications):
            msg = 'Provided application is not an instance from '
            msg += '`valid_applications`!'
            raise ValueError(msg)
        for val in appl.numeric_values:
            if isinstance(val.value, np.ndarray):
                if self._avshape is None:
                    self._avshape = val.value.shape
                    self._avores = val.obj_resolution
                    self._avbbox = val.bbox
                    self._avepsg = val.crs
                c1 = self._avshape != val.value.shape
                c2 = self._avores != val.obj_resolution
                c3 = self._avbbox != val.bbox
                c4 = self._avepsg != val.crs
                if True in (c1, c2, c3, c4):
                    msg = 'Georeference of provided application values does not'
                    msg += 'match (either raster-shape, object-resolution, '
                    msg += 'bounding-box or crs/epsg)!'
                    raise ValueError(msg)
        self._apps.append(appl)

    def set_up_task(self, field:GeoDataFrame=None):
        """
        Processing the provided applications (see :func:`add_application`) to 
        create appropriate georaster information.
        Numeric values of applications are converted to layers of the georaster.
        The shape of the layers results in the following cases

        * if all numeric values from all applications are float values, the resulting raster will have (1, 1, n_numvals)
        * if at least one numeric value represents an application map with shape (n, m), then the raster will have (n, m, n_numvals); scalar numeric values will be simply upscaled by creating a (n, m) raster wher all values are equal

        Important note: numeric values which represent an application map and 
        which should be added to a task have to exhibit the same shape (ensured 
        in :func:`add_application`).
        :func:`units` is set to :class:`mef_agri.utils.misc.PixelUnits`.FLOAT32 
        and :func:`nodata_value` to ``numpy.nan``.

        ``field`` is only required, if all numeric application values are 
        scalar, i.e. only uniform applications have been performed in the task.

        :param field: one row of a geodataframe containing field geo-information, defaults to None
        :type field: geopandas.GeoDataFrame, optional
        :raises ValueError: if :func:`layer_index` has not been provided yet
        :raises ValueError: if ``field`` has not exactly one row
        :raises ValueError: if there are redundant applications and/or numeric values
        """
        if self.layer_index is None:
            msg = '`layer_index` not provided yet but it is necessary to set '
            msg += 'up the task/georaster!'
            raise ValueError(msg)
        if not self.META_APPL_KEY in self._meta.keys():
            self._meta[self.META_APPL_KEY] = {}
        
        i = 0
        for appl in self._apps:
            i += 1
            applinfo = {
                self.META_APPL_NAME: appl.__class__.__name__,
                self.META_APPL_MODULE: appl.__class__.__module__,
                self.META_APPL_NVALS: {},
                self.META_APPL_DVALS: {}
            }

            # processing numeric values of current application
            # i.e. becoming GeoRaster-layers
            for numval in appl.numeric_values:
                # processing layer-id
                lid = appl.name + f'-{str(i)}>' + numval.name
                self.layer_ids.append(lid)

                if isinstance(numval.value, float):
                    valfrom = self.LAYER_FROM_NUMVAL
                    if self._avshape is None:
                        layer = np.array([[[numval.value]]], dtype=np.float32)
                    else:
                        layer = np.ones(
                            self._avshape, dtype=np.float32
                        ) * numval.value
                else:
                    valfrom = self.LAYER_FROM_APPLMAP
                    layer = numval.value

                if self.raster is None:
                    self.raster = layer
                else:
                    self.raster = np.concatenate(
                        (self.raster, layer), axis=self.layer_index
                    )
                
                # save information about numeric value to metadata
                # to reconstruct the corresponding application
                applinfo[self.META_APPL_NVALS][numval.name] = {
                    self.META_APPL_NVALS_LID: lid,
                    self.META_APPL_NVALS_UNIT: numval.unit,
                    self.META_APPL_NVALS_FROM: valfrom
                }

            # processing descriptive values of current application
            # i.e. being integrated into GeoRaster-metadata
            for descrval in appl.descriptive_values:
                applinfo[self.META_APPL_DVALS][descrval.name] = descrval.value
                
            # save metadata
            self._meta[self.META_APPL_KEY][appl.name + f'-{str(i)}'] = applinfo

        # final settings
        if self._avshape is None:
            if (field is None) or (len(field) != 1):
                msg = '`field` has to be a geopandas.GeoDataFrame containing '
                msg += 'exactly one row with field-information!'
                raise ValueError(msg)
            self.crs = field.crs.to_epsg()
            self.bounds = bbox_from_gdf(field)
            ores = max(
                self.bounds[2] - self.bounds[0],
                self.bounds[3] - self.bounds[1]
            )
        else:
            self.crs = self._avepsg
            self.bounds = self._avbbox
            ores = self._avores
        self.transformation = np.array([
            [ores, 0., self.bounds[0]],
            [0., -ores, self.bounds[3]],
            [0., 0., 1.]
        ])
        self.raster_shape = self.raster.shape
        self.units = PixelUnits.FLOAT32
        self.nodata_value = np.nan
        self._set_up = True

    @staticmethod
    def appl_name_from_layer_id(lid:str) -> str:
        """
        Extract application name from layer id.

        :param lid: layer-id (see :func:`layer_ids`)
        :type lid: str
        :return: application name to which layer-id belongs to
        :rtype: str
        """
        return lid.split('>')[0]

    @staticmethod
    def layer_id_from_appl_numval(appl_name:str, numval_name:str) -> str:
        pass

    @classmethod
    def from_directory(cls, directory):
        task = super().from_directory(directory)
        for appldef in task.metadata[task.META_APPL_KEY].values():
            appl:Application = getattr(
                import_module(appldef[task.META_APPL_MODULE]),
                appldef[task.META_APPL_NAME]
            )()
            for dvalname, dvalvalue in appldef[task.META_APPL_DVALS].items():
                dval = None
                for dvobj in appl.descriptive_values:
                    if dvobj.name == dvalname:
                        dval = dvobj
                dval.value = dvalvalue
            for nvalname, nvaldef in appldef[task.META_APPL_NVALS].items():
                nval = None
                for nvobj in appl.numeric_values:
                    if nvobj.name == nvalname:
                        nval = nvobj
                nval.unit = nvaldef[task.META_APPL_NVALS_UNIT]
                layer = task[nvaldef[task.META_APPL_NVALS_LID]]
                if nvaldef[task.META_APPL_NVALS_FROM] == task.LAYER_FROM_NUMVAL:
                    nval.value = float(layer[0, 0, 0])
                else:
                    nval.value = layer
            task.applications.append(appl)
        task._set_up = True
        return task

    @staticmethod
    def _check_date(val) -> datetime.date:
        return check_date(val)

    @staticmethod
    def _check_time(val) -> datetime.time:
        return check_time(val)
