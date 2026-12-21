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
        self._v1 = 1
        self._v2 = 2

    @property
    def var1(self):
        return self._v1

    @var1.setter
    def var1(self, val):
        self._v1 = val

    @property
    def var2(self):
        return self._v2

    @var2.setter
    def var2(self, val):
        self._v2 = val

class Test(object):
    def __init__(self):
        self._data = {
            'a': {
                'b': {
                    'c': None, 
                    'd': None
                }
            },
            'b': {
                'c': {
                    'd': None
                }
            }
        }

    def __getitem__(self, keys) -> Child:
        return self._data[keys[0]][keys[1]][keys[2]]

    def __setitem__(self, keys, value):
        if not keys[0] in self._data.keys():
            self._data[keys[0]] = {}
        if not keys[1] in self._data[keys[0]].keys():
            self._data[keys[0]][keys[1]] = {}
        self._data[keys[0]][keys[1]][keys[2]] = value

def find_bases(cls, bases):
    for base in cls.__bases__:
        bases.append(base)
        bases = find_bases(base, bases)
    return bases


if __name__ == '__main__':
    test = Test()
    test['a', 'b', 'c'] = Child()
    test['a', 'b', 'c'].var1 = 999
    print(test['a', 'b', 'c'].var1)


    tdict = {'a': ['x', 'y', 'z'], 'b': [1, 2, 3]}
    for a, b in zip(tdict['a'], tdict['b']):
        print(a, b)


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
