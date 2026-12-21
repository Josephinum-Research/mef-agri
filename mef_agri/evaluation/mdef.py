

class ModelTreeDefinition(object):
    class MQDefinition(object):
        def __init__(self, model_id:str, qtype:str, qname:str, unit:str):
            self._mid:str = model_id
            self._qt:str = qtype
            self._qn:str = qname
            self._qu:str = unit
            self._vs:list = []
            self._es:list[str] = []
            self._ds:list = []

        @property
        def mdef_key(self) -> tuple[str, str, str]:
            """
            :return: tuple which contains the keys to directly access model-quantities in :class:`ModelTreeDefinition`
            :rtype: tuple[str, str, str]
            """
            return self._mid, self._qt, self._qn

        @property
        def name(self) -> str:
            """
            :return: name of the quantity
            :rtype: str
            """
            return self._qn

        @property
        def unit(self) -> str:
            """
            :return: unit of the quantity
            :rtype: str
            """
            return self._qu

        @property
        def values(self) -> list:
            """
            settable
            
            Can be also provided as scalar value. 
            When accessing this property, it will be returned as list with one 
            entry in this case.

            :return: values for model-quantity in the specified evaluation interval
            :rtype: list[any]
            """
            if not isinstance(self._vs, list):
                return [self._vs,]
            return self._vs

        @values.setter
        def values(self, values):
            self._vs = values

        @property
        def epochs(self) -> list[str]:
            """
            settable
            
            Can be also provided as scalar value
            When accessing this property, it will be returned as list with one 
            entry in this case

            If no epochs are provided for model-states, -parameters or 
            paremeter-functions, the initial evluation epoch should be used in 
            such cases.
            For observations it is necessary to provide the epochs.

            :return: epochs/iso-formatted dates for :func:`values`
            :rtype: list[str]
            """
            if isinstance(self._es, str):
                return [self._es,]
            return self._es

        @epochs.setter
        def epochs(self, epochs):
            self._es = epochs

        @property
        def distributions(self) -> list:
            """
            settable

            The dictionary to define a distribution has to contain

            * the mandatory key ``distr_id`` with an appropriate value (see :class:`mef_agri.evaluation.stats_utils.DISTRIBUTIONS`)
            * remaining keys according to specified ``distr_id`` (see :func:`mef_agri.evaluation.stats_utils.RVSampler.get_sampled_values`)

            If the distribution varies with time, it can be also a list of 
            dictionaries with appropriate distribution information (i.e. same 
            length as :func:`values` and :func:`epochs`).
            
            It can provided as one dict (i.e. stationary distribution).
            In this case, it will be returned as a list with same length as 
            :func:`values`, when accessing this property.

            :return: definition of the quantity's distribution 
            :rtype: list[dict]
            """
            if isinstance(self._ds, dict):
                return [self._ds for i in range(len(self.values))]
            return self._ds

        @distributions.setter
        def distributions(self, distributions):
            self._ds = distributions

    def __init__(self, mtree, init_epoch:str):
        from ..models.tree import ModelTree
        from ..models.base import Quantities as Q

        self._mtree:ModelTree = mtree
        self._iepoch:str = init_epoch
        self._mqs:dict = {}
        mtree.iterate_connected_trees = True
        mtree.iteration_start = None
        mtree.iteration_direction = mtree.IDIR_DOWN
        mtree.iteration_order = mtree.IORDER_H
        for model in mtree:
            self._mqs[model.model_id] = {
                Q.STATE: {}, Q.PARAM: {}, Q.PFUNC: {}, Q.OBS: {}
            }

    @property
    def quantities(self) -> dict:
        return self._mqs

    @property
    def initial_epoch(self) -> str:
        """
        :return: iso-formatted date-string with initial epoch of model-tree-definition (one day before first evaluation epoch)
        :rtype: str
        """
        return self._iepoch

    @property
    def model_tree(self):
        return self._mtree

    def _check_keys(self, keys:tuple[str, str, str]):
        if not keys[0] in self._mqs.keys():
            msg = f'`{keys[0]}` is not available as model-id in '
            msg += '`ModelTreeDefinition.quantities`!'
            raise KeyError(msg)
        if not keys[1] in self._mqs[keys[0]].keys():
            msg = f'`{keys[1]}` is not a valid quantity-type - see '
            msg += '`mef_agri.models.base.__QS__`!'
            raise KeyError(msg)

    def __getitem__(self, keys:tuple[str, str, str]) -> MQDefinition:
        self._check_keys(keys)
        if not (keys[2] in self._data[keys[0]][keys[1]].keys()):
            self._data[keys[0]][keys[1]][keys[2]] = self.MQDefinition(*keys)
        return self._data[keys[0]][keys[1]][keys[2]]

    def __setitem__(self, keys:tuple[str, str, str], value:MQDefinition):
        self._check_keys(keys)
        if not isinstance(value, self.MQDefinition):
            msg = 'Value which should be set has to be an instance of '
            msg += '`ModelTreeDefinition.MQDefinition`!'
            raise TypeError(msg)
        self._data[keys[0]][keys[1]][keys[2]] = value
