from copy import deepcopy
from datetime import date
from pandas import DataFrame

from .utils import Units
from ..evaluation.stats_utils import DISTRIBUTION_TYPE


class BranchDefinition(object):
    """
    Class to define a branch in the model tree.
    A branch is a model in the tree together with all its downstream models 
    (i.e. child-models, granchilds and so on).
    There are two possibilities to define a branch

    * define the branch-model itself with ``model_id`` or ``model_hints``
    * if the branch-model-id is contained in a group (``child_group``) of another model (``parent_id`` or ``parent_hints``) and the model-id is not known

    In the second case, it is necessary to provide also ``position_in_group``!

    """
    def __init__(
            self,
            brdef_id:str,
            model_id:str|None=None,
            model_hints:str|list[str]|None=None,
            parent_id:str|None=None,
            parent_hints:str|list[str]|None=None,
            child_group:str|None=None,
            position_in_group:int|None=None
        ):
        """
        :param brdef_id: id for the BranchDefinition-instance which is used in a model-tree when the same BranchDefinition is used multiple times
        :param model_id: id of the model defining the branch, defaults to None
        :type model_id: str | None, optional
        :param model_hints: hints to find ``model_id``, defaults to None
        :type model_hints: str | list[str] | None, optional
        :param parent_id: id of the parent model containing the model defining the branch, defaults to None
        :type parent_id: str | None, optional
        :param parent_hints: hints to find ``parent_id``, defaults to None
        :type parent_hints: str | list[str] | None, optional
        :param child_group: name of the group (within model with ``parent_id``) containing the model defining the branch, defaults to None
        :type child_group: str | None, optional
        :param position_in_group: position of the model defining the branch in ``child_group``, defaults to None
        :type position_in_group: int | None, optional
        """
        self._id = brdef_id
        self._mid:str = model_id
        if (model_hints is not None) and isinstance(model_hints, str):
            model_hints = [model_hints,]
        self._mhints:list[str] = model_hints
        self._pid:str = parent_id
        self._phints:list[str] = parent_hints
        self._cgroup:str = child_group
        self._cgpos:int = position_in_group

    @property
    def bdid(self) -> str:
        """
        :return: id of the BranchDefinition
        :rtype: str
        """
        return self._id

    @property
    def model_id(self) -> str:
        """
        :return: see argument ``model_id`` of the constructor
        :rtype: str
        """
        return self._mid

    @model_id.setter
    def model_id(self, mid):
        self._mid = mid

    @property
    def model_hints(self) -> list[str]:
        """
        :return: see argument ``model_hints`` of the constructor
        :rtype: list[str]
        """
        return self._mhints

    @property
    def parent_id(self) -> str:
        """
        :return: see argument ``parent_id`` of the constructor
        :rtype: str
        """
        return self._pid

    @property
    def parent_hints(self) -> list[str]:
        """
        :return: see argument ``parent_hints`` of the constructor
        :rtype: list[str]
        """
        return self._phints

    @property
    def child_group(self) -> str:
        """
        :return: see argument ``child_group`` of the constructor
        :rtype: str
        """
        return self._cgroup

    @property
    def position_in_group(self) -> int:
        """
        :return: see argument ``position_in_group`` of the constructor
        :rtype: int
        """
        return self._cgpos


class ModelTree(object):
    """
    Crop and soil models are connected and arranged in a tree-representation.
    Thus, there is one root/top-level model (``model`` argument in the 
    initialization) and further models are added by decorating attributes of a 
    parent-model (instance of a class inheriting from 
    :class:`mef_agri.models.base.Model`)  with the decorator 
    :func:`mef_agri.models.base.Model.is_child_model`.

    An unique model-id is assigned to each model in the model-tree. 
    This id corresponds to the ``model_id`` attribute of 
    :class:`mef_agri.models.base.Model`. 
    The model-id is designed like an absolute path, where each level corresponds 
    to the name of the model (``model_name`` attribute of 
    :class:`mef_agri.models.base.Model`). 
    The separation character is a point or dot.
    The :func:`extend_model_tree` method is used to create the appropriate 
    model-id and it extends the dictionary (``_tree`` attribute or property
    :func:`tree_dict`) which represents the model tree and holds references to 
    all models.
    An example of ``_tree`` is shown in the following where the root 
    model name is *m1* and its two child models *m2* and *m3*

    .. code-block::

        self._tree = {
            'm1': {
                'ref': mdl1,  # object reference
                'parent_id': None,  # no parent for the root model
                'child_ids': ['m1.m2', 'm1.m3']
            },
            'm1.m2': {
                'ref': mdl2,  # object reference
                'parent_id': 'm1',
                'child_ids: []
            },
            'm1.m3': {
                'ref': mdl3,  # object reference
                'parent_id': 'm1',
                'child_ids: []
            }
        }

    The model-tree can be iterated 

    .. code-block::

        for model in model_tree_instance:
            ...

    where the loop argument is the model-instance representing the currently 
    iterated tree-node.
    The starting point/node can be set with :func:`iteration_start` which is 
    the top-level model per default.
    If it is another model in the tree, the "iteration-direction" matters.
    There are two possibilities

    * ModelTree.IDIR_DOWN (default) - loop everything below the starting node
    * ModelTree.IDIR_UP - loop only the direct ancestors of the starting node (i.e. side-branches are not looped)

    :param model: root/top-level model in the tree
    :type model: :class:`mef_agri.models.base.Model`
    """
    IDIR_DOWN = 'down'
    IDIR_UP = 'up'
    IORDER_HORIZONTAL = 'horizontal'
    IORDER_VERTICAL = 'vertical'

    def __init__(self, model) -> None:
        # class private variables
        self._toplvl:str = model.model_name
        self._tree:dict = {model.model_name: {
            'ref': model, 'parent_id': None, 'child_ids': []
        }}
        self._nps:int = None
        self._conn:dict = {}
        self._sbr:dict = {}

        # iterator variables
        self._istart:str = None
        self._inext:str = None
        self._iall:bool = None
        self._idir:str = self.IDIR_DOWN
        self._iorder:str = self.IORDER_VERTICAL
        self._iconn:bool = True
        self._ioix:int = None
        self._itix:int = None
        self._ipchilds:list[list[str]] = None
        self._itrees:list[ModelTree] = None
        self._ilvl:int = None

    @property
    def iteration_start(self) -> str:
        """
        settable

        Set the starting point (i.e. model-id of tree-node) when using 
        :class:`ModelTree` as iterator.
        It defaults to ``None``, thus iterating the whole tree starting from 
        :func:`toplevel_model_id` and depending on 
        :func:`iterate_connected_trees` also connected trees

        :return: model-id which acts as start point for the iteration through the model-tree
        :rtype: str
        """
        return self._istart

    @iteration_start.setter
    def iteration_start(self, istart):
        self._istart = istart

    @property
    def iteration_direction(self) -> str:
        """
        settable

        Set the iteration-direction (and order), see class-variables starting 
        with ``IDIR_``.
        Default is ``ModelTree.IDIR_DOWN``.

        :return: the direction (and order) of iteration from :func:`iteration_start`
        :rtype: str
        """
        return self._idir

    @iteration_direction.setter
    def iteration_direction(self, idir):
        self._idir = idir

    @property
    def iteration_order(self) -> str:
        """
        settable

        Set the order when iterating the downstream models in the tree.

        * ModelTree.IORDER_HORIZONTAL - models will be iterated "level-wise" 
        
            1. ``'m1'`` 
            2. ``'m1.mX1'`` - ``'m1.mXn'`` 
            3. ``'m1.mX1.mY1'`` to ``'m1.mX1.mYn'``
            4. ``'m1.mX2.mY1'`` to ``'m1.mX2.mYn'``
            5 ...
            6. ``'m1.mXn.mY1'`` to ``'m1.mXn.mYn'``
            7. ...

        * ModelTree.IORDER_VERTICAL - models will be iterated "branch-wise"

            1. ``'m1'``
            2. ``'m1.mX1'``
            3. ``'m1.mX1.mY1'``
            4. ...
            5. ``'m1.mX2'``
            6. ``'m1.mX2.mY1'``
            7. ...

        :return: the order of iteration, ``'horizontal'`` => level-wise or ``'vertical'`` => branch-wise
        :rtype: str
        """
        return self._iorder

    @iteration_order.setter
    def iteration_order(self, iorder):
        self._iorder = iorder

    @property
    def iterate_connected_trees(self) -> bool:
        """
        settable

        :return: flag to indicate if connected trees should be also iterated, defaults to ``True``
        :rtype: bool
        """
        return self._iconn

    @iterate_connected_trees.setter
    def iterate_connected_trees(self, iconn):
        self._iconn = iconn

    @property
    def iteration_level(self) -> int:
        """
        :return: level in the tree of currently iterated node (root-level=1)
        :rtype: int
        """
        return self._ilvl

    @property
    def n_particles(self) -> int:
        """
        :return: number of particles (i.e. realization or values) representing the distributions of the model quantities
        :rtype: int
        """
        return self._nps
    
    @n_particles.setter
    def n_particles(self, value:int):
        self._nps = value

    @property
    def toplevel_model_id(self) -> str:
        """
        :return: model-id of the top-level model in the model-tree (i.e. its model-name)
        :rtype: str
        """
        return self._toplvl

    @property
    def tree_dict(self) -> dict:
        """
        :return: model-tree representation as dictionary
        :rtype: dict
        """
        return self._tree

    @property
    def model_ids(self) -> list[str]:
        """
        :return: ids of the models in the tree (also connected trees are considered)
        :rtype: list[str]
        """
        ret = list(self._tree.keys())
        for tree in self._conn.values():
            ret += list(tree._tree.keys())
        return ret
    
    @property
    def model_ids_intern(self) -> list[str]:
        """
        :return: ids of the models in the tree (neglecting connected trees)
        :rtype: list[str]
        """
        return list(self._tree.keys())
    
    @property
    def models(self) -> list:
        """
        :return: references to the objects representing the models in the tree (also connected trees are considered)
        :rtype: list
        """
        ret = []
        for entry in self._tree.values():
            ret.append(entry['ref'])
        for tree in self._conn.values():
            for entry in tree._tree.values():
                ret.append(entry['ref'])
        return ret
    
    @property
    def models_intern(self) -> list:
        """
        :return: references to the objects which are in the own tree (models in connected trees are ignored)
        :rtype: list
        """
        ret = []
        for entry in self._tree.values():
            ret.append(entry['ref'])
        return ret

    def extend_model_tree(
            self, parent_model_id:str, child_model_name:str
        ) -> str:
        """
        Get the desired structure of the model-id in the model-tree. The 
        returned model-id can be seen as an absolute path, where the 
        individual levels correspond to the model names which are separated by 
        points.
        This method is used by :func:`mef_agri.models.base.Models.is_child_model`

        :param parent_model_id: model-id of the parent-model (attribute ``model_id`` of :class:`mef_agri.models.base.Model`)
        :type parent_model_id: str
        :param child_model_name: name of the child-model (attribute ``model_name`` of :class:`mef_agri.models.base.Model`)
        :type child_model_name: str
        :return: unique model-id in the tree
        :rtype: str
        """
        mid = parent_model_id + '.' + child_model_name
        self._tree[mid] = {
            'ref': None,
            'parent_id': parent_model_id,
            'child_ids': []
        }
        self._tree[parent_model_id]['child_ids'].append(mid)
        return mid

    def add_model_reference(self, model) -> None:
        """
        Add a model-reference to the model tree. 
        This method is used by :func:`mef_agri.models.base.Models.is_child_model`.

        :param model: object representing a model
        :type model: :class:`mef_agri.models.base.Model`
        """
        # add reference to child model to the tree
        self._tree[model.model_id]['ref'] = model

    def get_model_id_from_relative_path(self, model_id:str, relpath:str) -> str:
        """
        Get the model-id from a given relative path representing the way of 
        "walking" through the model tree. A relative path starts with a dot 
        followed either by 
        
        * the model names (attribute ``model_name`` of :class:`mef_agri.models.base.Model`) which means to go "down" in the model-tree 
        * or the string ``__parent__`` indicating to go "up" in the model tree.

        :param model_id: model-id of the model which is the "starting point" of the provided relative path
        :type model_id: str
        :param relpath: the relative path representing the way to the desired model in the model tree
        :type relpath: str
        :raises ValueError: if ``relpath`` does not start with a dot
        :return: model-id of the desired model
        :rtype: str
        """
        if not relpath.startswith('.'):
            msg = 'A relative path has to start with a dot `.` followed either '
            msg += 'by the model names (i.e. going down the model tree) '
            msg += 'or `__parent__`-terms (i.e. going up the model tree).'
            raise ValueError(msg)

        mid = deepcopy(model_id)
        for model_name in relpath.split('.')[1:]:
            if model_name == '__parent__':
                mid = self._tree[mid]['parent_id']
            else:
                mid += '.' + model_name
        return mid

    def _get_model_check_qname(self, qname:str, model_id:str):
        qmdl = self.get_model(model_id)
        if qmdl is None:
            msg = 'Provided `model_id` is not available neither in this model '
            msg += 'tree nor in the connected model trees.'
            raise ValueError(msg)
        if not qname in qmdl.quantity_names:
            msg = 'Provided `qname` not available in the specified `model_id`.'
            raise ValueError(msg)
        
        return qmdl
    
    def get_model(self, model_id:str):
        """
        Get model from model-tree or from other connnected model-trees. If 
        return value is ``None``, no model with provided ``model_id`` is found.

        :param model_id: model-id of the required model
        :type model_id: str
        :return: object representing the requested model
        :rtype: :class:`mef_agri.models.base.Model`
        """
        if model_id in self._tree.keys():
            return self._tree[model_id]['ref']
        else:
            for tree in self._conn.values():
                if model_id in tree._tree.keys():
                    return tree._tree[model_id]['ref']
                
    def has_model(self, model_id:str) -> bool:
        """
        Check if the model-tree contains a model.

        :param model_id: model-id of requested model
        :type model_id: str
        :return: boolean indicator
        :rtype: bool
        """
        if self.get_model(model_id) is None:
            return False
        else:
            return True
                
    def get_qinfos(self, qname:str, model_id:str) -> dict:
        """
        Get information about a model-quantity (see arguments of 
        :func:`ssc_csm.models.base.Model.is_quantity`)

        :param qname: name of the model-quantity
        :type qname: str
        :param model_id: model-id of the model containing the required quantity
        :type model_id: str
        :return: dictionary with quantity information (keys: ``qtype``, ``unit``, ``distr_type``, ``epoch`` in the case of observations)
        :rtype: dict
        """
        return self.get_model(model_id)._qs[qname]
    
    def is_q_discrete(self, qname:str, model_id:str) -> bool:
        """
        Check if quantity exhibits a discrete distribution

        :param qname: name of the model-quantity
        :type qname: str
        :param model_id: model-id of the model containing the required quantity
        :type model_id: str
        :return: boolean indicator
        :rtype: bool
        """
        dt = self.get_qinfos(qname, model_id)['distr_type']
        return True if dt == DISTRIBUTION_TYPE.DISCRETE else False

    def get_quantity(self, qname:str, model_id:str, unit=None):
        """
        Get a model-quantity from a model in the model-tree. 
        If it is not found, also the connected trees are screened. 
        If ``unit`` is provided, the appropriate conversion is applied.

        :param qname: name of the quantity in the model
        :type qname: str
        :param model_id: id of the model which contains the quantity
        :type model_id: str
        :param unit: desired unit of the requested quantity (see :class:`mef_agri.models.utils.__UNITS__`), defaults to None
        :type unit: str, optional
        :return: requested quantity
        :rtype: any
        """
        if unit is None:
            return getattr(self._get_model_check_qname(qname, model_id), qname)
        value =  getattr(self._get_model_check_qname(qname, model_id), qname)
        usrc = self.get_model(model_id)._qs[qname]['unit']
        return Units.convert(value, usrc, unit)
    
    def get_obs_epoch(self, obs_name:str, model_id:str) -> date:
        """
        Returns the epoch of the current observations.

        :param obs_name: name of the observation (i.e. quantity) in the model
        :type obs_name: str
        :param model_id: id of the model wich contains the quantity
        :type model_id: str
        :return: epoch of the observation
        :rtype: datetime.date
        """
        qmdl = self._get_model_check_qname(obs_name, model_id)
        if not (obs_name in qmdl.observation_names):
            return
        return qmdl._qs[obs_name]['epoch']
    
    def set_quantity(
            self, qname:str, model_id:str, value, unit=None, epoch:date=None
        ) -> None:
        """
        Set the value of a quantity in a model in the tree. 
        If ``unit`` is provided and ``value`` is not a dict (i.e. set a 
        :class:`mef_agri.models.utils.PFunction`), 
        the appropriate conversion is applied.

        :param qname: name of the quantity in the model
        :type qname: str
        :param model_id: id of the model which contains the quantity
        :type model_id: str
        :param value: value which should be set for the quantity
        :type value: float or 1D numpy.ndarray, dict for `PFunction`
        :param unit: unit of the provided value (see :class:`mef_agri.models.utils.__UNITS__`), defaults to None
        :type unit: str, optional
        :param epoch: epoch of an observation, which is necessary to indicate new incoming observations
        :type epoch: datetime.date
        """
        qmdl = self._get_model_check_qname(qname, model_id)
        if isinstance(value, dict):
            from .utils import PFunction
            pf = PFunction()
            pf.define(value)
            setattr(qmdl, qname, pf)
            return
        if qname in qmdl.observation_names:
            if epoch is None:
                msg = 'Setting an observation requires to pass an epoch!'
                raise ValueError(msg)
            qmdl._qs[qname]['epoch'] = epoch
        if unit is None:
            setattr(qmdl, qname, value)
            return
        utrg = qmdl._qs[qname]['unit']
        setattr(qmdl, qname, Units.convert(value, unit, utrg))

    def check_conditions(self, ignore_connected:bool=False) -> None:
        """
        Iterates all models in the tree (also models in connected trees) and 
        calls all methods which represent a condition (see 
        :func:`mef_agri.models.base.Model.is_condition`)

        :param ignore_connected: indicator if models from connected trees should be ignored
        :type ignore_connected: bool
        """
        mdls = self.models_intern if ignore_connected else self.models
        for mdl in mdls:
            for cname in mdl._cs:
                getattr(mdl, cname)()

    def connnect(self, tree) -> None:
        """
        Connect two model trees. This method does the connection bi-directional, 
        i.e. it sets the provided model-tree object in the ``_conn`` 
        dictionary of this model-tree object and vice versa. Thus, it is not 
        necessary to call this method a second time from the provided model-tree 
        object.
        The ``_conn`` dictionary holds the reference to the model-tree object 
        with its key being equal to the model-id of the root/top-level model.

        :param tree: model-tree object which should be connected to this model-tree object
        :type tree: :class:`mef_agri.models.tree.ModelTree`
        """
        self._conn[tree._toplvl] = tree
        tree._conn[self._toplvl] = self

    def disconnect(self, tree) -> None:
        """
        Disconnect model-trees (i.e. remove the corresponding entries in the 
        ``_conn`` dictionaries of this model-tree and the provided model-tree).

        :param tree: model-tree object which should be disconnected from this model-tree object
        :type tree: :class:`mef_agri.models.tree.ModelTree`
        """
        if tree._toplvl in self._conn.keys():
            del self._conn[tree._toplvl]
        if self._toplvl in tree._conn.keys():
            del tree._conn[self._toplvl]

    def add_branch_definition(self, bd:BranchDefinition):
        """
        Add a BranchDefinition to the model tree.
        If no model-id is provided, the branch-defining node has to be searched 
        in the tree (which is done in this method).
        The BranchDefinition with the found model-id is saved within ModelTree 
        for efficiency reasons.

        :param bd: instance to define a branch in the tree
        :type bd: BranchDefinition
        :raises ValueError: if :func:`BranchDefinition.model_id` cannot be found in the tree or connected trees
        """
        if bd.model_id:
            midavlbl = False
            if bd.model_id in self.tree_dict.keys():
                midavlbl = True
            for tree in self._conn.values():
                if bd.model_id in tree.tree_dict.keys():
                    midavlbl = True
            if not midavlbl:
                msg = f'Provided model-id `{bd.model_id}` from '
                msg += 'BranchDefinition is not available in the model-tree '
                msg += 'as well as in the connected trees!'
                raise ValueError(msg)
        elif bd.model_hints:
            ...
        elif bd.parent_id:
            ...
        elif bd.parent_hints:
            ...

        self._sbr[bd.bdid] = bd

    def find_model_ids_by_hints(self, hints:list[str]) -> DataFrame:
        """
        Find models in the model-tree (and connected trees, depending on 
        :func:`iterate_connected_trees`) from provided ``hints`` containing 
        keywords.
        The returned dataframe has the columns ``'model_id'`` and ``'score'``.
        The latter contains values on how good a model-id matches the provided 
        keywords in ``hints``.
        The rows of the returned dataframe are sorted according to ``'score'``.

        :param hints: list containing keywords wich will be matched with the model-ids and model-names of model in the tree
        :type hints: list[str]
        :return: possible candidates which match (to a certain extent) with the provided ``hints``
        :rtype: pandas.DataFrame
        """
        def loop_candidate(tree, model_id, candidates, maxmatches):
            currlvl = 999
            tree.iterate_connected_trees = False
            if not model_id in tree.tree_dict.keys():
                return candidates, maxmatches
            tree.iteration_start = model_id
            for model in tree:
                nmatches = 0
                if tree.iteration_level > currlvl:
                    for candidate in candidates:
                        if candidate['tree_level'] < tree.iteration_level:
                            continue
                        candidates, maxmatches = loop_candidate(
                            tree, candidate['model_id'], candidates, maxmatches
                        )
                for hint in hints:
                    for mname in model.model_id.split('.'):
                        if hint in mname:
                            nmatches += 1
                if nmatches > 0:
                    if nmatches > maxmatches:
                        maxmatches = nmatches
                    currlvl = deepcopy(tree.iteration_level)
                    candidates.append(
                        {
                            'model_id': model.model_id,
                            'matches': nmatches,
                            'tree_level': tree.iteration_level
                        }
                    )
            return candidates, maxmatches

        self.iteration_direction = self.IDIR_DOWN
        self.iteration_order = self.IORDER_HORIZONTAL
        itrees = [self,]
        if self.iterate_connected_trees:
            itrees += list(self._conn.values())
        candidates, maxmatches = [], 0
        for tree in itrees:
            candidates, maxmatches = loop_candidate(
                tree, tree.toplevel_model_id, candidates, maxmatches
            )
        if len(candidates) == 0:
            return None
        df = DataFrame(candidates)
        df['score'] = (
            df['matches'] / df['tree_level'] + df['matches'] / maxmatches
        ) / 2.
        return df.sort_values('score', ignore_index=True, ascending=False)

    def find_model(
            self, 
            qname:str, 
            exclude_connected_trees:bool=False,
            qunit:str|None=None, 
            model_hints:str|list[str]|None=None, 
            all_hints_match:bool=True,
            get_multiple_candidates:bool=False,
            use_nearest:bool=False,
            mid_start_search:str|None=None,
            branch:BranchDefinition|None=None
        ):
        from .base import Model

        def loop_tree(tree:ModelTree, candidates:list[Model]):
            for minfo in tree.tree_dict.values():
                for mqn in minfo['ref'].quantity_names:
                    if mqn == qname:
                        candidates.append(minfo['ref'])
            return candidates

        candidates:list[Model] = []
        # find models which contain a quantity with name equal to `qname`
        # TODO apply `branch` if it is provided to narrow down the search space 
        # TODO in the model tree
        # TODO set self.iteration_start = bd.model_id and 
        # TODO self.iteration_direction = self.IDIR_DOWN then iterate the models
        candidates = loop_tree(self, candidates)
        if not exclude_connected_trees:
            for tree in self._conn.values():
                candidates = loop_tree(tree, candidates)
        
        if len(candidates) == 0:
            msg = 'Could not find a model containing a quantity with '
            msg += f'name=`{qname}`!'
            raise ValueError(msg)
        elif len(candidates) == 1:
            return candidates[0]

        # if there is more than one candidate, check if units match (i.e. they
        # are the same or can be converted into each other)
        if qunit is not None:
            cix = []
            for i in range(len(candidates)):
                model = candidates[i]
                qinfo = self.get_qinfos(qname, model.model_id)
                try:
                    Units.convert(1., qinfo['unit'], qunit)
                    cix.append(i)
                except Units.ConversionError:
                    pass
            candidates = [candidates[i] for i in cix]

            if len(candidates) == 0:
                msg = f'Could not find a model containing `{qname}` with '
                msg += 'appropriate units (i.e. not the same units or cannot '
                msg += 'be converted into each other)'
                raise ValueError(msg)
            elif len(candidates) == 1:
                return candidates[0]

        # if there is more than one candidate, the model ids are matched with 
        # the provided model_hints to filter the correct model
        if model_hints is not None:
            # TODO overwork this according to self.find_model_ids_by_hints(...)
            cix = []
            for i in range(len(candidates)):
                mid = candidates[i].model_id
                mmatch = [True for _ in model_hints]
                for j in range(len(model_hints)):
                    if not model_hints[j] in mid:
                        if all_hints_match:
                            mmatch = [False for _ in mmatch]
                            break
                        else:
                            mmatch[j] = False
                if True in mmatch:
                    cix.append(i)
            candidates = [candidates[i] for i in cix]

            if len(candidates) == 0:
                msg = f'Could not find a model containing `{qname}` having '
                msg = 'a model-id exhibiting matches with the provided hints!'
                raise ValueError(msg)
            elif len(candidates) == 1:
                return candidates[0]

        # `use_nearest` can be used to narrow down the desired model
        if use_nearest:
            if mid_start_search is None:
                # TODO raise error
                pass
            # find the model in the tree or connected trees
            start:dict = None
            if mid_start_search in self.tree_dict.keys():
                start = self.tree_dict[mid_start_search]
            else:
                if exclude_connected_trees:
                    msg = '`mid_start_search` not present in the model-tree '
                    msg += 'and `exclude_connected_trees=True`!'
                    raise ValueError(msg)
                for tree in self._conn.values():
                    if mid_start_search in tree.tree_dict.keys():
                        start = tree.tree_dict[mid_start_search]
                        break
                if start is None:
                    msg = '`mid_start_search` could not be found in the '
                    msg += 'model-tree and connected trees!'
                    raise ValueError(msg)

            # TODO traverse the tree up and down            

        if get_multiple_candidates:
            return candidates
        else:
            cmids = [mdl.model_id for mdl in candidates]
            msg = f'Could not uniquely determine a model containing {qname}.\n'
            msg += 'possible candidates are: ' + ', '.join(cmids)
            raise ValueError(msg)

    def __iter__(self):
        self._ipchilds = []
        if self.iteration_start is None:
            self._iall = True
            self._inext = self.toplevel_model_id
        else:
            self._iall = False
            self._inext = self.iteration_start
        self._itix = 0
        self._itrees = [self,]
        if self.iterate_connected_trees:
            self._itrees += list(self._conn.values())
        if self.iteration_order == self.IORDER_HORIZONTAL:
            self._ioix = 0
        elif self.iteration_order == self.IORDER_VERTICAL:
            self._ioix = -1
        return self

    def __next__(self):
        if self._inext is None:
            while True:
                self._itix += 1
                if self._itix >= len(self._itrees):
                    self._inext = None
                    break
                if self._iall:
                    ilook = self._itrees[self._itix].toplevel_model_id
                else:
                    ilook = self.iteration_start
                if ilook in self._itrees[self._itix].tree_dict.keys():
                    self._inext = ilook
                    self._ipchilds = []
                    break
            if self._inext is None:
                raise StopIteration

        tcurr = self._itrees[self._itix]
        mcurr = tcurr.tree_dict[self._inext]['ref']
        self._ilvl = len(mcurr.model_id.split('.'))
        if self.iteration_direction == self.IDIR_DOWN:
            if tcurr.tree_dict[mcurr.model_id]['child_ids']:
                self._ipchilds.append(
                    tcurr.tree_dict[mcurr.model_id]['child_ids']
                )
            if not self._ipchilds:
                self._inext = None
                return mcurr
            if not self._ipchilds[self._ioix]:
                while True:
                    del self._ipchilds[self._ioix]
                    if not self._ipchilds:
                        self._inext = None
                        return mcurr
                    if self._ipchilds[self._ioix]:
                        break
            self._inext = self._ipchilds[self._ioix][0]
            del self._ipchilds[self._ioix][0]

        elif self.iteration_direction == self.IDIR_UP:
            # will be None when approaching the toplevel-model => stop iteration
            self._inext = tcurr.tree_dict[mcurr.model_id]['parent_id']

        return mcurr
