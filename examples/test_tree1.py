from mef_agri.models.base import Model

################################################################################
#LEVEL5
class Model51(Model):
    pass


class Model52(Model):
    pass


class Model53(Model):
    pass


class Model54(Model):
    pass


class Model55(Model):
    pass


class Model56(Model):
    pass


class Model57(Model):
    pass


class Model58(Model):
    pass


class Model59(Model):
    pass


class Model510(Model):
    pass

################################################################################
#LEVEL4
class Model41(Model):
    @Model.is_child_model(Model51)
    def m51(self):
        pass

    @Model.is_child_model(Model52)
    def m52(self):
        pass

    @Model.is_child_model(Model53)
    def m53(self):
        pass


class Model42(Model):
    pass


class Model43(Model):
    @Model.is_child_model(Model54)
    def m54(self):
        pass


class Model44(Model):
    pass


class Model45(Model):
    @Model.is_child_model(Model55)
    def m55(self):
        pass

    @Model.is_child_model(Model56)
    def m56(self):
        pass


class Model46(Model):
    pass


class Model47(Model):
    @Model.is_child_model(Model57)
    def m57(self):
        pass

    @Model.is_child_model(Model58)
    def m58(self):
        pass


class Model48(Model):
    pass


class Model49(Model):
    @Model.is_child_model(Model59)
    def m59(self):
        pass

    @Model.is_child_model(Model510)
    def m510(self):
        pass


class Model410(Model):
    pass


################################################################################
#LEVEL3
class Model36(Model):
    @Model.is_child_model(Model49)
    def m49(self):
        pass

    @Model.is_child_model(Model410)
    def m410(self):
        pass


class Model35(Model):
    @Model.is_child_model(Model47)
    def m47(self):
        pass

    @Model.is_child_model(Model48)
    def m48(self):
        pass


class Model34(Model):
    @Model.is_child_model(Model45)
    def m45(self):
        pass

    @Model.is_child_model(Model46)
    def m46(self):
        pass


class Model33(Model):
    @Model.is_child_model(Model42)
    def m42(self):
        pass

    @Model.is_child_model(Model43)
    def m43(self):
        pass

    @Model.is_child_model(Model44)
    def m44(self):
        pass


class Model32(Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class Model31(Model):
    @Model.is_child_model(Model41)
    def m41(self):
        pass

################################################################################
#LEVEL2
class Model23(Model):
    @Model.is_child_model(Model34)
    def m34(self):
        pass

    @Model.is_child_model(Model35)
    def m35(self):
        pass

    @Model.is_child_model(Model36)
    def m36(self):
        pass


class Model22(Model):
    @Model.is_child_model(Model33)
    def m33(self):
        pass


class Model21(Model):
    @Model.is_child_model(Model31)
    def m31(self):
        pass

    @Model.is_child_model(Model32)
    def m32(self):
        pass

################################################################################
#LEVEL1
class Model1(Model):
    def __init__(self):
        super().__init__(model_name='m1')

    @Model.is_child_model(Model21)
    def m21(self):
        pass

    @Model.is_child_model(Model22)
    def m22(self):
        pass

    @Model.is_child_model(Model23)
    def m23(self):
        pass
