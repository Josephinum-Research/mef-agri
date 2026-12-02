from copy import deepcopy
from datetime import date
from pandas import DataFrame

from .utils import Units
from ..evaluation.stats_utils import DISTRIBUTION_TYPE


class SearchConstraint(object):
    """
    Search constraints which can be applied when screening a :class:`ModelTree` 
    for models.
    Connected trees are not considered in this class!
    Possible use-cases are

    * finding a model (or models) containing a specific quantity
    * finding a model which id matches provided hints (to a certain extent)

    """
    class Constraints(object):
        @property
        def NEAREST(self) -> int:
            """
            :return: combines :func:`NEAREST_ANCESTOR` and :func:`NEAREST_CHILD` and returns the closer one to :func:`SearchConstraint.node`
            :rtype: int
            """
            return 0

        @property
        def NEAREST_ANCESTOR(self) -> int:
            """
            :return: search for the nearest ancestor in the model-tree
            :rtype: int
            """
            return 1

        @property
        def NEAREST_CHILD(self) -> int:
            """
            :return: search for the nearest child in the model-tree
            :rtype: int
            """
            return 2

        @property
        def DOWNSTREAM(self) -> int:
            """
            :return: screen all downstream/child models
            :rtype: int
            """
            return 3

        @property
        def UPSTREAM_ANCESTORS(self) -> int:
            """
            :return: screen all ancestors
            :rtype: int
            """
            return 4

        @property
        def UPSTREAM_ALL(self) -> int:
            """
            :return: screen all upstream models, i.e. screen the ancestors and all their childs to the same level as :func:`SearchConstraint.node`
            :rtype: int
            """
            return 5

        @property
        def NEAREST_ALL(self) -> int:
            """
            :return: search for the nearest model in the whole model-tree
            :rtype: int
            """
            return 6

    def __init__(self):
        self._n:str = None
        self._c:int = None

    @property
    def node(self) -> str:
        """
        :return: node of the model-tree (i.e. a model-id) which acts as starting point to apply :func:`constraint`
        :rtype: str
        """
        return self._n

    @node.setter
    def node(self, node):
        self._n = node

    @property
    def constraint(self) -> int:
        """
        :return: search constraints (see :class:`SearchConstraint.Constraints` for possibilities)
        :rtype: int
        """
        return self._c

    @constraint.setter
    def constraint(self, constr):
        self._c = constr

    def find(self, tree:ModelTree, candidates:list[str]) -> list[str]:
        ncs = (
            self.Constraints.NEAREST, self.Constraints.NEAREST_ANCESTOR,
            self.Constraints.NEAREST_CHILD
        )
        notimpl = (self.Constraints.NEAREST_ALL, self.Constraints.UPSTREAM_ALL)

        if self.constraint in ncs:
            c1 = self.constraint in (
                self.Constraints.NEAREST_CHILD, self.Constraints.NEAREST
            )
            c2 = self.constraint in (
                self.Constraints.NEAREST_ANCESTOR, self.Constraints.NEAREST
            )
            if c1:
                mdown, cdown = self._find_down(tree, candidates, nearest=True)
                if self.constraint == self.Constraints.NEAREST_CHILD:
                    return mdown
            if c2:
                mup, cup = self._find_up_anc(tree, candidates, nearest=True)
                if self.constraint == self.Constraints.NEAREST_ANCESTOR:
                    return mup
            # Constraints.NEAREST has been chosen
            if cdown < cup:
                return mdown
            elif cdown > cup:
                return mup
            else:
                return mdown + mup

        elif self.constraint == self.Constraints.DOWNSTREAM:
            return self._find_down(tree, candidates)[0]
        elif self.constraint == self.Constraints.UPSTREAM_ANCESTORS:
            return self._find_up_anc(tree, candidates)[0]
        elif self.constraint in notimpl:
            msg = 'No search algorithm currently implemented for constraints: '
            msg += ', '.join([con.__name__ for con in notimpl])
            raise NotImplementedError(msg)
        else:
            msg = 'Provided value for `SearchConstraint.constraint` is invalid!'
            raise ValueError(msg)

    def _find_up_anc(
            self, tree:ModelTree, candidates:list[str], nearest:bool=False
        ) -> tuple[list[str], int]:
        t = deepcopy(tree)
        t.iteration_direction = t.IDIR_UP
        t.iteration_start = self.node
        
        ret, count = [], 0
        for model in t:
            count += 1
            if model.model_id in candidates:
                ret.append(model.model_id)
                if nearest:
                    break
        return ret, count

    def _find_down(
            self, tree:ModelTree, candidates:list[str], nearest:bool=False
        ) -> tuple[list[str], int]:
        t = deepcopy(tree)
        t.iteration_direction = t.IDIR_DOWN
        t.iteration_start = self.node
        t.iteration_order = t.IORDER_HORIZONTAL

        ret, count = [], None
        nlvl, finish_lvl = t.get_level(self.node), None
        for model in t:
            if (finish_lvl is not None) and (t.iteration_level > finish_lvl):
                break
            if model.model_id in candidates:
                count = t.iteration_level - nlvl
                ret.append(model.model_id)
                if nearest:
                    finish_lvl = t.iteration_level
        return ret, count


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
                if mid is None:
                    msg = 'Too much parents with respect to the model-tree!'
                    raise ValueError(msg)
            else:
                mid += '.' + model_name
        if not (mid in self.tree_dict.keys()):
            msg = 'Derived model-id from relative path is not present in the '
            msg += 'model-tree!'
            raise ValueError(msg)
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

    def get_level(self, model_id:str) -> int:
        return len(model_id.split('.'))
                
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

    def get_quantity(self, qname:str, model_id:str, unit:str|None=None):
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
        value =  getattr(self._get_model_check_qname(qname, model_id), qname)
        if unit is None:
            return value
        usrc = self.get_model(model_id)._qs[qname]['unit']
        return Units.convert(value, usrc, unit)

    def has_quantity(self, qname:str, model_id:str, unit:str|None=None) -> bool:
        """
        Check if the provided ``model_id`` contains a quantity with name equal to 
        ``qname``.
        If ``unit`` is provided, it is also checked if the conversion from 
        the units in the model with ``model_id`` to provided ``unit`` is 
        possible.

        :param qname: name of the quantity
        :type qname: str
        :param model_id: id of the desired model
        :type model_id: str
        :param unit: desired units of the model, defaults to None
        :type unit: str | None, optional
        :return: ``True`` if model contains quantity and (if ``unit`` is provided) unit conversion is possible 
        :rtype: bool
        """
        try:
            mdl = self._get_model_check_qname(qname, model_id)
        except:
            return False
        if unit is not None:
            try:
                Units.convert(1., mdl._qs[qname]['unit'], unit)
            except:
                return False
        return True
    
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

    def check_requirements(self, ignore_connected:bool=False):
        from .base import Model
        from .requ import Requirement

        def loop_tree(tree:ModelTree):
            for node in tree.tree_dict.values():
                mdl:Model = node['ref']
                for rname in mdl.requirements:
                    requ:Requirement = getattr(mdl, rname)
                    requ.check()

        loop_tree(self)
        if not ignore_connected:
            for tree in self._conn.values():
                loop_tree(tree)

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

    def find_model_ids_by_hints(
            self, hints:list[str], exclude_connected_trees:bool=False,
            constraint:SearchConstraint|None=None
        ) -> DataFrame:
        """
        Find models in the model-tree (and connected trees, depending on 
        :func:`iterate_connected_trees`) from provided ``hints`` containing 
        keywords.
        The returned dataframe has the columns ``'model_id'`` and ``'score'``.
        The latter contains values on how good a model-id matches the provided 
        keywords in ``hints``.
        The rows of the returned dataframe are sorted according to ``'score'``.
        If ``constraint`` is provided, the model-ids in the dataframe will be 
        used as candidates for :func:`SearchConstraint.find`.

        :param hints: list containing keywords wich will be matched with the model-ids and model-names of model in the tree
        :type hints: list[str]
        :param exclude_connected_trees: flag to indicate of connected trees should be also screened, defaults to False
        :type exclude_connected_trees: bool, optional
        :param constraint: additional search constraint to narrow down the possible models, defaults to None
        :type constraint: SearchConstraint | None, optional
        :return: possible candidates which match (to a certain extent) with the provided ``hints`` and ``constraint`` (if provided)
        :rtype: pandas.DataFrame
        :raises ValueError: if no model-id can be found which matches with any of the provided ``hints``
        :raises ValueError: if no model-id remains after applying the ``constraint``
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
        if exclude_connected_trees:
            self.iterate_connected_trees = False
        itrees = [self,]
        if self.iterate_connected_trees:
            itrees += list(self._conn.values())
        candidates, maxmatches = [], 0
        for tree in itrees:
            candidates, maxmatches = loop_candidate(
                tree, tree.toplevel_model_id, candidates, maxmatches
            )
        if len(candidates) == 0:
            msg = 'No model-id could be found which matches any of the '
            msg += 'provided ``hints``!'
            raise ValueError(msg)
        df = DataFrame(candidates)
        df['score'] = (
            df['matches'] / df['tree_level'] + df['matches'] / maxmatches
        ) / 2.
        df = df.sort_values('score', ignore_index=True, ascending=False)
        if constraint is None:
            return df
        else:
            mids = constraint.find(self, df['model_id'].values.tolist())
            if not mids:
                msg = 'No match remains when applying `hints` and `constraint`!'
                raise ValueError(msg)
            return df[df['model_id'].isin(mids)]

    def find_model_id_in_group(
            self, 
            group_name:str,
            position_in_group:int,
            parent_id:str|None=None,
            parent_hints:list[str]|None=None,
            parent_constraint:SearchConstraint|None=None,
            exclude_connected_trees:bool=False
        ) -> str:
        """
        Find a model-id which is contained in a group of a parent-model.
        This method is useful when the model-id of of such a child-model is not 
        known, e.g. for a soil-model which contains several layer-models which 
        can be named in different conventions.
        Such layer-models exhibit a natural hierarchy through the depth of the 
        layer which can be exploited by ``position_in_group``.
        In such a case, the model-developer should add these child-models 
        appropriately into groups when using the 
        :func:`mef_agri.models.base.Model.is_child_model` decorator.

        :param group_name: name of the group (must not match exactly but can also be part of the correct group-name)
        :type group_name: str
        :param position_in_group: position/index of the desired model in the group
        :type position_in_group: int
        :param parent_id: model-id of the parent containing the group, defaults to None
        :type parent_id: str | None, optional
        :param parent_hints: hints to find the model-id of the parent containing the group, defaults to None
        :type parent_hints: list[str] | None, optional
        :param parent_constraint: constraint to narrow down possible candidate model-ids of the desired parent, defaults to None
        :type parent_constraint: SearchConstraint | None, optional
        :param exclude_connected_trees: flag to indicate if connected trees should be screened, defaults to False
        :type exclude_connected_trees: bool, optional
        :raises ValueError: if both, ``parent_id`` and ``parent_hints`` are not provided
        :raises ValueError: if no unique model-id could be determined from ``parent_hints``
        :raises ValueError: if the provided group name is not present in the grop of the parent-model
        :return: model-id of the desired model
        :rtype: str
        """
        if (parent_id is None) and (parent_hints is None):
            msg = 'Either provide `parent_id` or `parent_hints`! Otherwise '
            msg += '`find_model_in_group` cannot be used.'
            raise ValueError(msg)

        if (parent_id is None) and (parent_hints is not None):
            cs = self.find_model_ids_by_hints(
                parent_hints, exclude_connected_trees=exclude_connected_trees,
                constraint=parent_constraint
            )
            cmax = cs[cs['score'] == cs.idxmax()['score']]
            if len(cmax) > 1:
                msg = 'Could not uniquely determine a model from the provided '
                msg += 'hints in `parent_hints`!'
                raise ValueError(msg)
            parent_id = cmax['model_id'].values[0]

        pmdl = self.get_model(parent_id)
        gname = None
        for group in pmdl.child_model_groups.keys():
            if group_name in group:
                gname = group
                break
        if gname is None:
            msg = f'Provided group-name `{group_name}` is not present in '
            msg += f'the child-groups of\n`{parent_id}`!'
            raise ValueError(msg)
        cname = pmdl.child_model_groups[gname][position_in_group]
        return pmdl + '.' + cname

    def find_model_ids_by_quantity(
            self, 
            qname:str, 
            qunit:str, 
            exclude_connected_trees:bool=False,
            model_hints:str|list[str]|None=None, 
            constraint:SearchConstraint|None=None,
            get_multiple_candidates:bool=True,
        ) -> list[str]:
        """
        Find ids of models which contain the provided quantity with name 
        ``qname`` and where the conversion between model-units and provided 
        units ``qunit`` is possible.

        :param qname: name of quantity
        :type qname: str
        :param qunit: unit if quantity
        :type qunit: str
        :param exclude_connected_trees: flag to indicate if connected trees should be screened for the desired model, defaults to False
        :type exclude_connected_trees: bool, optional
        :param model_hints: hints to narrow down possible candidate-models, defaults to None
        :type model_hints: str | list[str] | None, optional
        :param constraint: constraint to narrow down possible candidate-models, defaults to None
        :type constraint: SearchConstraint | None, optional
        :param get_multiple_candidates: flag to indicate if it is ok when there are multiple candidate-models, defaults to True
        :type get_multiple_candidates: bool, optional
        :raises ValueError: if no model can be found with the provided input
        :raises ValueError: if multiple models have been found but only one is required (i.e. when ``get_multiple_candidates=False``)
        :return: ids of candidate-models
        :rtype: list[str]
        """
        if model_hints is not None:
            candidates = self.find_model_ids_by_hints(
                model_hints, exclude_connected_trees=exclude_connected_trees,
                constraint=constraint
            )['model_id'].values.tolist()
        else:
            if exclude_connected_trees:
                candidates = self.model_ids_intern
            else:
                candidates = self.model_ids

        # filter candidates if they contain `qname` with appropriate unit conv.
        candidates = [
            cand for cand in candidates if self.has_quantity(
                qname, cand, unit=qunit
            )
        ]

        # apply possibly provided constraint if not already done in the course 
        # of finding candidates with ``model_hints``
        if (model_hints is None) and (constraint is not None):
            candidates = constraint.find(self, candidates)

        if len(candidates) == 0:
            msg = f'Could not find a model which contains {qname}!'
            raise ValueError(msg)
        elif (len(candidates) == 1) or get_multiple_candidates:
            return candidates
        else:
            msg = 'Could not uniquely determine a model which contains '
            msg += f'{qname}. Possible candidates are:\n'
            msg + '- \n'.join(candidates)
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
        self._ilvl = self.get_level(mcurr.model_id)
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
