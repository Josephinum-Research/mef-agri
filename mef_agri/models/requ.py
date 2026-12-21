import numpy as np

from .utils import PFunction


class RequirementError(Exception):
    def __init__(self, *args):
        super().__init__(*args)


class SearchNodeDef(object):
    def __init__(self):
        self._intree:bool = False
        self._hints:list[str] = None
        self._mgrp:str = None
        self._igrp:int = None
        self._pid:str = None
        self._phints:list[str] = None

    @property
    def in_tree(self) -> bool:
        return self._intree

    @in_tree.setter
    def in_tree(self, intree):
        self._intree = intree

    @property
    def hints(self) -> list[str]:
        return self._hints

    @hints.setter
    def hints(self, hints):
        if isinstance(hints, str):
            hints = [hints,]
        self._hints = hints

    @property
    def model_group(self) -> str:
        return self._mgrp

    @model_group.setter
    def model_group(self, mgrp):
        self._mgrp = mgrp

    @property
    def pos_in_group(self) -> int:
        return self._igrp

    @pos_in_group.setter
    def pos_in_group(self, igrp):
        self._igrp = igrp

    @property
    def parent_id(self) -> str:
        return self._pid

    @parent_id.setter
    def parent_id(self, pid):
        self._pid = pid

    @property
    def parent_hints(self) -> list[str]:
        return self._phints

    @parent_hints.setter
    def parent_hints(self, hints):
        if isinstance(hints, str):
            hints = [hints,]
        self._phints = hints

    def get_model_id(self, mtree) -> str:
        if self.hints is not None:
            candidates = mtree.find_model_ids_by_hints(
                self.hints, exclude_connected_trees=self.in_tree
            )
            cix = candidates['score'] == candidates['score'].max()
            if len(candidates[cix]) > 1:
                msg = 'Cannot uniquely determine a starting node for a '
                msg += 'search-constraint!'
                raise ValueError(msg)
            return candidates[cix].values[0]
        else:
            return mtree.find_model_id_in_group(
                self.model_group, 
                position_in_group=self.pos_in_group,
                parent_id=self.parent_id,
                parent_hints=self.parent_hints, 
                exclude_connected_trees=self.in_tree
            )

    @classmethod
    def in_group(
        cls, model_group:str, pos_in_group:int, parent_id:str|None=None,
        parent_hints:list[str]|str|None=None, in_tree:bool=False
    ):
        snd = cls()
        cls.model_group = model_group
        cls.pos_in_group = pos_in_group
        if (parent_id is None) and (parent_hints is None):
            msg = 'Either define `parent_id` or `parent_hints`, otherwise it '
            msg += 'is not possible to determine the search node!'
            raise ValueError(msg)
        cls.parent_id = parent_id
        cls.parent_hints = parent_hints
        cls.in_tree = in_tree
        return snd

    @classmethod
    def from_hints(cls, hints:list[str]|str, in_tree:bool=False):
        snd = cls()
        cls.hints = hints
        cls.in_tree = in_tree
        return snd


class Requirement(object):
    """
    This class represents a quantity from a model in the model tree 
    required by another model in the model tree.
    Via the ``value`` property, it is possible to get the quantity and also a 
    setter is implemented, if one wants to change the value of the quantity 
    in the foreign model of the model tree.
    Unit conversion is considered when the ``value`` property is called through 
    the usage of the :func:`mef_agri.models.tree.ModelTree.get_quantity` method.

    An instance of ``Requirement`` is callable if the underlying quantity is of 
    type :class:`mef_agri.models.utils.HPFunction`.
    In this case the provided value is passed to the ``__call__()`` method of 
    the HPFunction and the computed value is returned (``numpy.ndarray``).

    The constructor accepts many quantities which will be used to determine 
    appropriate model ids in :func:`check`.

    * If ``model_ids`` are provided, a check will be performed if it is/they are available in the model tree - if yes, no further steps will be performed
    * else, the other information will be used to find candidate models with :func:`mef_agri.models.tree.ModelTree.find_model_ids_by_quantity`

    """
    class GetMethods(object):
        MEAN_ = 'mean'
        MEDIAN_ = 'median'
        SUM_ = 'sum'
        MAX_ = 'max'
        MIN_ = 'min'

        @property
        def MEAN(self) -> str:
            return self.MEAN_

        @property
        def MEDIAN(self) -> str:
            return self.MEDIAN_

        @property
        def SUM(self) -> str:
            return self.SUM_

        @property
        def MAX(self) -> str:
            return self.MAX_

        @property
        def MIN(self) -> str:
            return self.MIN_

    class SetMethods(object):
        SAME_ = 'same'
        DISTRIBUTE_EQUAL_ = 'equal'
        DISTRIBUTE_ = 'distribute'

        @property
        def SAME(self) -> str:
            """
            :return: set the same value to all models being represented by :class:`Requirement`
            :rtype: str
            """
            return self.SAME_

        @property
        def DISTRIBUTE_EQUAL(self) -> str:
            """
            :return: divide provided value by the number of models being represented by :class:`Requirement`
            :rtype: str
            """
            return self.DISTRIBUTE_EQUAL_

        @property
        def DISTRIBUTE(self) -> str:
            """
            When using as setter, a dictionary has to be provided with keys 

            * ``'value'`` - value which should be distributed
            * ``'fractions'`` - list containing fractions of value which should be set to the corresponding model (list elements will be normalized!)

            Important Note!

            Such a setter can only be applied to models (represented by 
            :class:`Requirement`) which exhibit a hierarchy being the same as 
            ``'fractions'``!
            This is realized in a model where child models are contained in a 
            group (see :func:`mef_agri.models.base.Model.is_required`) and where 
            each of this child models has a specified position in this group!

            :return: distribute provided ``'value'`` according to ``'fractions'`` to models represented by :class:`Requirement`
            :rtype: str
            """
            return self.DISTRIBUTE_

    def __init__(
            self, 
            qname:str, 
            unit:str,
            requ_model,
            model_ids:str|list[str]|None=None,
            model_hints:str|list[str]|None=None,
            unique:bool=False,
            in_tree:bool=True,
            search_constraint:int|None=None,
            search_node_def:SearchNodeDef|None=None
        ):
        """
        :param qname: name of the quantity
        :type qname: str
        :param unit: unit of the quantity
        :type unit: str
        :param requ_model: instance of model which requires the quantity
        :type requ_model: _type_
        :param model_ids: id(s) of model(s) which should contain the quantity, defaults to None
        :type model_ids: str | list[str] | None, optional
        :param model_hints: hints to find the model which contains the desired quantity, defaults to None
        :type model_hints: str | list[str] | None, optional
        :param search_constraint: constraint to narrow down search are in model-tree to find the model which contains the desired quantity, defaults to None
        :type search_constraint: int | None, optional
        :param search_node_def: define the search node which is used as starting point if ``search_constraint`` should be applied, if ``None``, ``requ_model`` will be used for that
        :type search_node_def: SearchNodeDef | None, optional
        :param unique: flag to indicate if a unique model containing ``qname`` is required, defaults to False
        :type unique: bool, optional
        :param in_tree: flag to indicate that corresponding model should only be searched in the same model-tree, defaults to True
        :type in_tree: bool, optional
        """
        from .tree import SearchConstraint
        from .base import Model

        self._qname:str = qname
        self._qunit:str = unit
        self._rmdl:Model = requ_model
        self._unique:bool = unique
        self._intree:bool = in_tree
        self._gqm = self._rmdl.model_tree.get_quantity

        self._mids:str|list[str] = model_ids
        if isinstance(model_hints, str):
            model_hints = [model_hints,]
        self._mh:list[str]|None = model_hints
        self._sc:SearchConstraint|None = None
        if search_constraint is not None:
            self._sc = SearchConstraint()
            self._sc.constraint = search_constraint
            if search_node_def is None:
                self._sc.node = self._rmdl.model_id
            else:
                self._sc.node = search_node_def.get_model_id(
                    self._rmdl.model_tree
                )

        self._mvgm:str = None
        self._mvsm:str = None
        self._checked:bool = False

    @property
    def model_ids(self) -> str|list[str]:
        """
        :return: model-id(s) to which required quantity(ies) belong to
        :rtype: str|list[str]
        """
        if not self._checked:
            self.check()
        return self._mids

    @property
    def get_method(self) -> str:
        """
        settable

        :return: default method which is used when accessing :func:`value` and the requirement represents multiple quantities, defaults to ``'mean'``
        :rtype: str
        """
        return self._mvgm

    @get_method.setter
    def get_method(self, mvgm):
        self._mvgm = mvgm

    @property
    def set_method(self) -> str:
        """
        settable

        :return: default method which is used when using :func:`value` as setter and the requirement represents multiple quantities, defaults to ``'mean'``
        :rtype: str
        """
        return self._mvsm

    @set_method.setter
    def set_method(self, mvsm):
        self._mvsm = mvsm

    @property
    def value(self):
        return self._get_method(self.get_method)

    @property
    def mean(self):
        return self._get_method(self.GetMethods.MEAN)

    @property
    def median(self):
        return self._get_method(self.GetMethods.MEDIAN)

    @property
    def sum(self):
        return self._get_method(self.GetMethods.SUM)

    @property
    def max(self):
        return self._get_method(self.GetMethods.MAX)

    @property
    def min(self):
        return self._get_method(self.GetMethods.MIN)

    @value.setter
    def value(self, value):
        self._set_method(self.set_method, value)

    @value.setter
    def value_same(self, value):
        self._set_method(self.SetMethods.SAME, value)

    @value.setter
    def value_distribute_equal(self, value):
        self._set_method(self.SetMethods.DISTRIBUTE_EQUAL, value)

    @value.setter
    def value_distribute(self, vdef):
        self._set_method(self.SetMethods.DISTRIBUTE, vdef)

    def check(self):
        """
        Check if the requirement can be satisfied based on the input and 
        information passed to the constructor of this class.
        If yes, the model-id(s) to get the corresponding quantity/ies are 
        appropriately set.
        If not an exception is raised.
        """
        err_prefix = f'\tRequesting model -> {self._rmdl.__class__.__name__}\n'
        err_prefix = f'\tQuantity name -> {self._qname} [{self._qunit}]\n'

        tree = self._rmdl.model_tree
        if self._mids is not None:
            if isinstance(self._mids, list):
                if self._unique:
                    msg = err_prefix + 'Multiple model-ids have been provided '
                    msg += 'but a unique model is required!'
                    raise RequirementError(msg)
                for ix in range(len(self._mids)):
                    self._mids[ix] = self._check_model_id(
                        self._mids[ix], err_prefix
                    )
            else:
                self._mids = self._check_model_id(self._mids, err_prefix)
            return

        try:
            mids = tree.find_model_ids_by_quantity(
                self._qname, self._qunit, model_hints=self._mh, 
                constraint=self._sc, exclude_connected_trees=self._intree
            )
        except Exception as exc:
            raise RequirementError(err_prefix + str(exc))

        if len(mids) == 0:
            msg = err_prefix = 'Could not find a model containing '
            msg += f'{self._qname} with provided additional information!'
            raise RequirementError(msg)
        elif self._unique:
            if (len(mids) > 1):
                msg = err_prefix + 'Could not find a unique model containing '
                msg += f'{self._qname} with the provided additional '
                raise RequirementError(msg + 'information!')
            else:
                self._mids = mids[0]
        else:
            self._mids = mids

    def _check_model_id(self, mid:str, err_prefix:str) -> str:
        if mid.startswith('.'):
            try:
                mid = self._rmdl.model_tree.get_model_id_from_relative_path(
                    self._rmdl.model_id, self._mid
                )
            except Exception as exc:
                raise RequirementError(err_prefix + str(exc))
        if not self._rmdl.model_tree.has_quantity(
            self._qname, mid, unit=self._qunit
        ):
            msg = err_prefix + f'Model with proivided id {mid}'
            msg += f' does not contain {self._qname} or it contains it, '
            msg += f'but units {self._qunit} are not aprropriate!'
            raise RequirementError(msg)
        return mid

    def _get_method(self, gm:str):
        if not self._checked:
            self.check()

        if isinstance(self._mids, str):
            return self._gqm(self._qname, self._mids, self._qunit)
        
        if gm is None:
            msg = 'No default get-method is specified when mulitple '
            msg += 'quantities are required and using `Requirement.value`!'
            raise RequirementError(msg)
        elif gm == self.GetMethods.MEAN:
            return np.mean(self._get_multi_values(), axis=0)
        elif gm == self.GetMethods.MEDIAN:
            return np.median(self._get_multi_values(), axis=0)
        elif gm == self.GetMethods.SUM:
            return np.sum(self._get_multi_values(), axis=0)
        elif gm == self.GetMethods.MAX:
            return np.max(self._get_multi_values(), axis=0)
        elif gm == self.GetMethods.MIN:
            return np.min(self._get_multi_values(), axis=0)
        else:
            msg = 'Provided get-method is not supported!'
            raise RequirementError(msg)

    def _get_multi_values(self) -> np.ndarray:
        margs = [(self._qname, mid, self._qunit) for mid in self._mids]
        return np.vstack([np.atleast_2d(self._gqm(*args)) for args in margs])

    def _set_method(self, sm:str, value):
        if not self._checked():
            self.check()
        if isinstance(self._mids, str):
            self._rmdl.model_tree.set_quantity(
                self._qname, self._mids, value, unit=self._qunit
            )
        if sm is None:
            msg = 'No default set-method is specified when multiple '
            msg += 'quantities are required and using `Requirement.value`!'
            raise RequirementError(msg)
        elif sm in (self.SetMethods.SAME, self.SetMethods.DISTRIBUTE_EQUAL):
            val = \
                value if sm == self.SetMethods.SAME else value / len(self._mids)
            for mid in self._mids:
                self._rmdl.model_tree.set_quantity(
                    self._qname, mid, val, unit=self._qunit
                ) 
        elif sm == self.SetMethods.DISTRIBUTE:
            if isinstance(self._mids, str):
                msg = '`value_distribute` can only be used when `Requirement` '
                msg += 'represents multiple quantities from multiple models!'
                raise RequirementError(msg)
            if (
                (not isinstance(value, dict)) or 
                ('value' not in value.keys()) or 
                ('fractions' not in value.keys())
            ):
                msg = 'Value provided to `value_distribute` has to be of type '
                msg += '`dict` with keys `value` and `fractions`!'
                raise RequirementError(msg)
            if len(self._mids) != len(value['fractions']):
                msg = 'Provided `fractions` to `value_distribute` do not have same '
                msg += 'length as `model_ids`!'
                raise RequirementError(msg)
            sumfr = 0
            for fr in value['fractions']:
                sumfr += fr
            for fr, mid in zip(value['fractions'], self._mids):
                val = value['value'] * (fr / sumfr)
                self._rmdl.model_tree.set_quantity(
                    self._qname, mid, val, unit=self._qunit
                )
        else:
            msg = 'Provided set-method is not supported!'
            raise RequirementError(msg)

    def __call__(self, value) -> np.ndarray:
        """
        A required quantity is callable if the underlying quantity is of type 
        `PFunction`. In this case, `value` is directly passed to the 
        `__call__` of the `PFunction`.

        :param value: value which is passed to `__call__` of `PFunction`
        :type value: numpy.ndarray
        :return: computed value from underlying `PFunction`
        :rtype: numpy.ndarray
        """
        if not isinstance(self.value, PFunction):
            msg = 'Only required quantities of type `HPFunction` are callable!'
            raise RequirementError(msg)
        self.value(value)