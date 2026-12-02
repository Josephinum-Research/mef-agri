import numpy as np

from .utils import PFunction, Units


class RequirementError(Exception):
    def __init__(self, *args):
        super().__init__(*args)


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
    """
    def __init__(
            self, 
            qname:str, 
            unit:str,
            requ_model,
            model_ids:str|list[str]|None=None,
            model_hints:str|list[str]|None=None,
            model_constraint:int|None=None,
            model_group:str|None=None,
            group_pos:int|None=None,
            parent_id:str|None=None,
            parent_hints:str|list[str]|None=None,
            parent_constraint:int|None=None,
            unique:bool=False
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
        :param model_constraint: constraint to narrow down search are in model-tree to find the model which contains the desired quantity, defaults to None
        :type model_constraint: int | None, optional
        :param model_group: name of the group which the model containing desired quantity belongs to, defaults to None
        :type model_group: str | None, optional
        :param group_pos: position/index in ``model_group``, defaults to None
        :type group_pos: int | None, optional
        :param parent_id: model-id of the parent which contains ``model_group``, defaults to None
        :type parent_id: str | None, optional
        :param parent_hints: hints to find parent which should contain ``model_group``, defaults to None
        :type parent_hints: str | list[str] | None, optional
        :param parent_constraint: constraint to narrow down search area in model-tree to find parent containing ``model_group``, defaults to None
        :type parent_constraint: int | None, optional
        :param unique: flag to indicate if a unique model containing ``qname`` is required, defaults to False
        :type unique: bool, optional
        """
        from .tree import SearchConstraint
        from .base import Model

        self._qname:str = qname
        self._qunit:str = unit
        self._rmdl:Model = requ_model
        self._unique:bool = unique
        self._gqm = self._rmdl.model_tree.get_quantity

        self._mids:str|list[str] = model_ids
        if isinstance(model_hints, str):
            model_hints = [model_hints,]
        self._mh:list[str]|None = model_hints
        self._mc:SearchConstraint|None = None
        if model_constraint is not None:
            self._mc = SearchConstraint()
            self._mc.node = self._rmdl.model_id
            self._mc.constraint = model_constraint
        self._mg:str|None = model_group
        self._mgi:int|None = group_pos
        self._pid:str|None = parent_id
        if isinstance(parent_hints, str):
            parent_hints = [parent_hints,]
        self._ph:list[str]|None = parent_hints
        self._pc:SearchConstraint|None = None
        if parent_constraint is not None:
            self._pc = SearchConstraint()
            self._pc.node = self._rmdl.model_id
            self._pc.constraint = parent_constraint

        self._mvgm:str = None

    @property
    def get_method(self) -> str:
        """
        :return: default method which is used when accessing :func:`value` and the requirement represents multiple quantities, defaults to ``'mean'``
        :rtype: str
        """
        return self._mvgm

    @get_method.setter
    def get_method(self, mvgm):
        self._mvgm = mvgm

    @property
    def value(self):
        """
        :return: get the requested quantity from the model tree (also acts as setter)
        :rtype: numpy.ndarray
        """
        if isinstance(self._mids, str):
            return self._gqm(self._qname, self._mids, self._qunit)
        else:
            if self.get_method is None:
                msg = 'No default get-method is specified when mulitple '
                msg += 'quantities are required and using `Requirement.value`!'
                raise ValueError(msg)
            if self.get_method == self.__class__.mean.__name__:
                return self.mean
            elif self.get_method == self.__class__.median.__name__:
                return self.median
            elif self.get_method == self.__class__.sum.__name__:
                return self.sum
            elif self.get_method == self.__class__.max.__name__:
                return self.max
            elif self.get_method == self.__class__.min.__name__:
                return self.min
            else:
                msg = 'Provided get-method is not supported!'
                raise ValueError(msg)

    @value.setter
    def value(self, value):
        if isinstance(self._mids, str):
            self._rmdl.model_tree.set_quantity(
                self._qname, self._mids, value, unit=self._qunit
            )
        else:
            # TODO
            raise NotImplementedError()

    @property
    def mean(self):
        if isinstance(self._mids, str):
            return self.value
        return np.mean(self._get_multi_values(), axis=0)

    @property
    def median(self):
        if isinstance(self._mids, str):
            return self.value
        return np.median(self._get_multi_values(), axis=0)

    @property
    def sum(self):
        if isinstance(self._mids, str):
            return self.value
        return np.sum(self._get_multi_values(), axis=0)

    @property
    def max(self):
        if isinstance(self._mids, str):
            return self.value
        return np.max(self._get_multi_values(), axis=0)

    @property
    def min(self):
        if isinstance(self._mids, str):
            return self.value
        return np.min(self._get_multi_values(), axis=0)

    def check(self):
        """
        Check if the requiremnt can be satisfied based on the input and 
        information passed to the constructor of this class.
        If yes, the model-id(s) to get the corresponding quantity/ies are 
        appropriately set.
        If not an exception is raised.
        """
        # TODO when should checks be done if the requesting model is in 
        # TODO zone-tree and required quantity in a crop-tree???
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
                constraint=self._mc
            )
        except Exception as exc:
            raise RequirementError(err_prefix + str(exc))

        if self._mg is not None:
            try:
                mid = tree.find_model_id_in_group(
                    self._mg, self._mgi, parent_id=self._pid, 
                    parent_hints=self._ph, parent_constraint=self._pc
                )
            except Exception as exc:
                raise RequirementError(err_prefix, str(exc))

            if not (mid in mids):
                if self._unique:
                    msg = err_prefix + 'Model found with '
                    msg += '`ModelTree.find_model_id_in_group` does not match '
                    msg += 'with models found with '
                    msg += '`ModelTree.find_model_ids_by_quantity`!'
                    raise RequirementError(msg)
                else:
                    mids.append(mid)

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

    def _get_multi_values(self) -> np.ndarray:
        margs = [(self._qname, mid, self._qunit) for mid in self._mids]
        return np.vstack([np.atleast_2d(self._gqm(*args)) for args in margs])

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