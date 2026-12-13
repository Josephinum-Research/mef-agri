from test_tree1 import Model1

class Base(object):
    def __init__(self):
        pass

class Parent(Base):
    def __init__(self):
        super().__init__()

class Child(Parent):
    def __init__(self):
        super().__init__()


if __name__ == '__main__':
    m1 = Model1()
    m2 = m1.__class__()
    #m1.model_tree.iteration_start = m1.m23.m35.model_id
    #m1.model_tree.iteration_direction = m1.model_tree.IDIR_UP_ALL
    #m1.model_tree.iteration_order = m1.model_tree.IORDER_H
    #for model in m1.model_tree:
    #    print(model.model_id)
