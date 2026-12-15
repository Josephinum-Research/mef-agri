from importlib import import_module
from inspect import isclass

from test_tree1 import Model1, Model

class Base(object):
    def __init__(self):
        pass

class OtherBase(object):
    def __init__(self):
        pass

class Parent(Base):
    def __init__(self):
        super().__init__()

class Child(Parent, OtherBase):
    def __init__(self):
        super().__init__()

class Test(object):
    def __init__(self):
        pass


def find_bases(cls, bases):
    for base in cls.__bases__:
        bases.append(base)
        bases = find_bases(base, bases)
    return bases


if __name__ == '__main__':
    print(Base == Base)
    #module = import_module(Model.__module__)
    #for cname, cont in module.__dict__.items():
    #    if isclass(cont):
    #    #if hasattr(cont, '__base__'):
    #        print(cname)

    #m1.model_tree.iteration_start = m1.m23.m35.model_id
    #m1.model_tree.iteration_direction = m1.model_tree.IDIR_UP_ALL
    #m1.model_tree.iteration_order = m1.model_tree.IORDER_H
    #for model in m1.model_tree:
    #    print(model.model_id)
