from ..base import Model


class SoilModel(Model):
    """
    This helper-class can be used for soil-models containing layer child models.
    It has a class variable :obj:`LAYER_GROUP` to have a common group name for 
    layer-models (see :func:`Model.is_child_model` and 
    :func:`Model.child_model_groups`).
    Additionally, it automatically sets the dimensions of the layer-models in 
    the :func:`initialize` method if :func:`max_depth` is provided.
    """
    LAYER_GROUP = 'layers'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._maxd:float = None

    @property
    def max_depth(self) -> float:
        """
        settable

        Set it in the constructor of the child class or before the super-call 
        in the :func:`initialize` method.
        If it is not provided, the dimensions/quantities

        * thickness
        * depth
        * center_depth 
          
        of the layer-child-models have to be set manually

        :return: maximum depth of the soil which should be modeled with layers
        :rtype: float
        """
        return self._maxd

    @max_depth.setter
    def max_depth(self, value):
        self._maxd = value

    def initialize(self, epoch):
        super().initialize(epoch)
        if self.max_depth is None:
            return
        
        lcont = self.child_model_groups[self.LAYER_GROUP]
        lt = self.max_depth / len(lcont['models'])
        i = 0
        for lix, lmname in zip(lcont['ix'], lcont['models']):
            if lix is None:
                msg = f'Order/position of layer model {lmname} is not '
                msg += 'specified!'
                raise ValueError(msg)
            lmdl = getattr(self, self.model_id + '.' + lmname)
            lmdl.thickness = lt
            lmdl.depth = i * lt
            lmdl.center_depth = lmdl.depth - 0.5 * lt
            i += 1
