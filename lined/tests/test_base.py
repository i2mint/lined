"""Tests for base.py"""

import copy
import pickle
from functools import partial
from inspect import signature

from i2 import Sig
from lined.base import (
    Fnode,
    Line,
    LineParametrized,
    _merge_funcs_and_named_funcs,
    log_calls,
)
import pytest


class my_class:
    """A simple class with one method"""

    def add_one(self, x):
        return x + 1


class my_other_class:
    """Another simple class with one method"""

    def add_one(self, x):
        return x + 2


first = my_class()
f = first.add_one

second = my_class()
g = second.add_one

third = my_other_class()
h = third.add_one

i = lambda x: 2 * x


def j(x: int):
    return 2 * x + 1


@pytest.mark.parametrize(
    "funcs_tuple",
    [
        (f,),
        (f, g),
        (f, g, h),
        (f, g, h, i),
        (f, g, h, i, j),
        (f, g, h, i, j, f, g, h, i, j),
    ],
)
def test_merge_funcs_and_named_funcs(funcs_tuple):
    """Test that no function is lost after merging"""
    assert len(_merge_funcs_and_named_funcs(funcs_tuple, named_funcs={})[0]) == len(
        funcs_tuple
    ), "Merging resulted in losing at least one function"


class Scale:
    """A callable object that keeps a function, and a name, of its own."""

    def __init__(self, func, factor):
        self.func = func
        self.factor = factor
        self.name = "inner"
        self.first_arg_position_only = "mine"

    def __call__(self, x):
        return self.func(x) * self.factor


def add_one(x):
    return x + 1


def _pickled(x):
    return pickle.loads(pickle.dumps(x))


def test_a_step_that_is_a_callable_object_is_the_one_called():
    scale = Scale(add_one, 10)
    assert Fnode(scale)(1) == 20
    assert Line(scale, str)(1) == "20"
    assert Line(add_one, scale)(1) == 30
    assert LineParametrized(add_one, scale)(1) == 30


def test_a_node_keeps_its_own_name_and_settings():
    node = Fnode(Scale(add_one, 10), name="scale")
    assert (node.name, node.__name__) == ("scale", "scale")  # Scale has no __name__
    assert node.first_arg_position_only is False
    assert Fnode(add_one, name="plus").name == "plus"


def test_step_names_survive_a_slice():
    line = Line(("plus", add_one), ("scale", Scale(add_one, 10)), ("text", str))
    assert list(line[1:].named_funcs) == ["scale", "text"]
    assert list(line["plus":"text"].named_funcs) == ["plus", "scale"]
    assert line[1:](1) == "20"
    assert line[1:]["text"](5) == "5"


def test_a_line_of_builtins_can_be_sliced():
    line = Line(sum, str)
    assert line[0]([1, 2]) == 3
    assert line[:1]([1, 2]) == 3
    assert line[1](3) == "3"


def test_slicing_leaves_the_functions_as_they_were():
    def scaled(x, factor=2):
        return x * factor

    before = dict(vars(scaled)), scaled.__defaults__, signature(scaled)
    line = Line(add_one, scaled)
    assert line[1](3) == 6
    assert str(signature(line[1])) == "(x, factor=2)"
    assert (dict(vars(scaled)), scaled.__defaults__, signature(scaled)) == before


def test_a_slice_that_starts_with_a_method_takes_its_argument_by_name():
    line = Line(add_one, first.add_one)
    assert str(signature(line[1])) == "(x)"


def test_a_node_of_a_node_is_a_node_of_its_function():
    assert Fnode(Fnode(add_one)) == Fnode(add_one)
    assert Fnode(Fnode(Fnode(add_one, name="plus"))) == Fnode(add_one, name="plus")
    line = Line(add_one, first.add_one, str)
    assert line[0:].funcs == line.funcs
    assert [f.func for f in line[0:][0:].funcs] == [f.func for f in line.funcs]


@pytest.mark.parametrize("line_type", [Line, LineParametrized])
def test_a_slice_of_a_slice_takes_its_first_argument_by_name(line_type):
    def scaled(x, factor=2):
        return x * factor

    line = line_type(add_one, scaled)[0:][1:]
    assert line(x=3) == 6


@pytest.mark.parametrize("line_type", [Line, LineParametrized])
def test_no_step_is_lost_when_the_steps_of_a_line_are_reused(line_type):
    two = line_type(add_one, add_one)
    assert line_type(*two.funcs, add_one)(0) == 3
    assert line_type(*two.funcs, *two.funcs)(0) == 4


def test_no_step_is_lost_when_a_name_looks_like_a_numbered_one():
    steps = ("f_2", add_one), ("f", add_one), ("f", add_one)
    assert Line(*steps)(0) == 3
    assert list(Line(*steps).named_funcs) == ["f_2", "f", "f_3"]


def add(a, b=0):
    return a + b


@pytest.mark.parametrize("steps", [(add, str, str), (add, int, str), (add, ("n", str))])
def test_a_builtin_keeps_its_signature_under_another_name(steps):
    line = LineParametrized(*steps)
    assert line(1, b=2) in (3, "3")
    assert LineParametrized(*line.funcs)(1, b=2) in (3, "3")


def test_what_was_set_on_a_node_stays_when_it_becomes_a_step():
    node = Fnode(add)
    node.__signature__ = Sig("(a)")
    node.tag = "mine"
    for line in Line(node, str), Line(node, str)[0:]:
        assert list(signature(line).parameters) == ["a"]
        assert line.funcs[0].tag == "mine"


@pytest.mark.parametrize("line_type", [Line, LineParametrized])
@pytest.mark.parametrize(
    "reuse",
    [
        lambda line: line[0:],
        lambda line: line[0:][0:],
        lambda line: type(line)(*line.funcs),
    ],
)
def test_a_signature_set_on_a_later_step_stays_when_nodes_are_reused(line_type, reuse):
    def scaled(x, factor=2):
        return x * factor

    node = Fnode(scaled)
    node.__signature__ = Sig("(x)")
    line = line_type(add_one, node)
    again = reuse(line)
    assert signature(again) == signature(line)
    assert signature(again.funcs[1]) == signature(line.funcs[1])
    assert str(signature(line[1])).startswith("(x)")
    assert again(1) == 4


class Unequal:
    """A default that cannot be compared, as a numpy array of several values."""

    def __eq__(self, other):
        raise ValueError("The truth value is ambiguous")


def _with_a_default_that_does_not_compare(x, w=Unequal()):
    return x


def _with_two_position_only(x, y=float("nan"), /, z=1):
    return x


@pytest.mark.parametrize("line_type", [Line, LineParametrized])
@pytest.mark.parametrize("again", [lambda x: x, copy.deepcopy, _pickled])
@pytest.mark.parametrize(
    "func", [_with_a_default_that_does_not_compare, _with_two_position_only]
)
def test_a_later_step_can_be_sliced_whatever_its_signature(line_type, again, func):
    line = again(line_type(add_one, func))
    assert line[1](3) == line[1:](3) == 3
    assert line[0:](3) == line_type(*line.funcs)(3) == 4
    kinds = [p.kind for p in signature(line[1]).parameters.values()]
    assert kinds == [p.kind for p in signature(func).parameters.values()]


@pytest.mark.parametrize("again", [lambda x: x, copy.deepcopy, _pickled])
@pytest.mark.parametrize("sig", ["(a, b, /)", "(a, /)", "(*args)", "(k=1)", "()"])
def test_a_signature_set_on_a_node_comes_back_as_it_was_set(again, sig):
    node = Fnode(add)
    node.__signature__ = Sig(sig)
    flagged = again(Fnode(node, first_arg_position_only=True))
    assert str(signature(Fnode(flagged))) == str(signature(node))
    flagged.__signature__ = Sig("(later)")
    assert list(signature(Fnode(flagged)).parameters) == ["later"]


def test_a_node_with_a_call_of_its_own_is_the_one_called():
    class Doubled(Fnode):
        def __call__(self, *args, **kwargs):
            return 2 * super().__call__(*args, **kwargs)

    assert Line(Doubled(add_one), str)(1) == "4"
    assert Line(add_one, Doubled(add_one))[1:](1) == 4


class AddTo:
    """A callable object, without a __name__."""

    def __init__(self, amount):
        self.amount = amount

    def __call__(self, x):
        return x + self.amount


@pytest.mark.parametrize("line_type", [Line, LineParametrized])
@pytest.mark.parametrize("step", [AddTo(1), partial(add, 1)])
def test_a_step_without_a_name_is_logged_under_the_name_of_the_step(line_type, step):
    logs = []
    line = line_type(step, str, ("last", partial(int, base=16)))
    logged = log_calls(line, logs.append)
    assert logged(10) == 17
    first, *_ = line.named_funcs
    assert logs == [f"{first}(10, )", "str(11, )", "last('11', )"]


@pytest.mark.parametrize("args", [(), (lambda func, args, kwargs: "add_to(1, )",)])
def test_a_line_that_is_logged_twice_keeps_the_names_of_its_steps(args):
    logs = []
    once = log_calls(Line(("add_to", AddTo(1))), logs.append, *args)
    assert log_calls(once, logs.append)(1) == 2
    assert logs == ["add_to(1, )"] * 2


def test_a_step_with_a_name_is_logged_under_the_name_of_its_function():
    logs = []
    log_calls(Line(("first", add), lambda x: x), logs.append)(1, b=2)
    assert logs == ["add(1, b=2)", "<lambda>(3, )"]


def test_what_to_log_is_given_the_function_of_the_step_itself():
    step, funcs = AddTo(1), []
    log_calls(Line(step), funcs.append, lambda func, args, kwargs: func)(1)
    assert funcs == [step]
