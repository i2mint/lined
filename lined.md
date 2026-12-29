> built 2026-12-29 19:23 UTC from 30cbd9b (master) · lined 0.1.25. Details: build_info.json

# index.html.md

Install: `pip install lined`

[Documentation](https://otosense.github.io/lined/)

# lined

Building simple pipelines, simply.

And lightly too! No dependencies. All with pure builtin python.

A really simple example:

```pydocstring
>>> from lined import Line
>>> p = Line(sum, str)
>>> p([2, 3])
'5'
```

A still quite simple example:

```pydocstring
>>> def first(a, b=1):
...     return a * b
>>>
>>> def last(c) -> float:
...     return c + 10
>>>
>>> f = Line(first, last)
>>>
>>> assert f(2) == 12
>>> assert f(2, 10) == 30
```

Let’s check out the signature of f:

```pydocstring
>>> from inspect import signature
>>>
>>> assert str(signature(f)) == '(a, b=1) -> float'
>>> assert signature(f).parameters == signature(first).parameters
>>> assert signature(f).return_annotation == signature(last).return_annotation == float
```

Border case: One function only

```pydocstring
>>> same_as_first = Line(first)
>>> assert same_as_first(42) == first(42)
```

# More?

## string and dot digraph representations

Line’s string representation (`__repr__`) and how it deals with callables that don’t have a `__name__` (hint: it makes one up):

```python
from lined.base import Line
from functools import partial

pipe = Line(sum, np.log, str, print, pipeline_name='some_name')
pipe
```

```default
Line(sum, log, str, print, unnamed_func_001, pipeline_name='some_name')
```

If you have [graphviz](https://pypi.org/project/graphviz/) installed, you can also do this:

```python
pipe.dot_digraph()
```

![image](https://user-images.githubusercontent.com/1906276/107063948-d23b0680-678f-11eb-88ce-1c0638175569.png)

And if you don’t, but have some other [dot language](https://www.graphviz.org/doc/info/lang.html) interpreter, you can just get the body (and fiddle with it):

```python
print('\n'.join(pipe.dot_digraph_body()))
```

```default
rankdir="LR"
sum [shape="box"]
log [shape="box"]
str [shape="box"]
print [shape="box"]
unnamed_func_001 [shape="box"]
sum -> log
log -> str
str -> print
print -> unnamed_func_001
```

Optionally, a pipeline can have an `input_name` and/or an `output_name`.
These will be used in the string representation and the dot digraph.

```python
pipe = Line(sum, np.log, str, print, input_name='x', output_name='y')
str(pipe)
```

```default
"Line(sum, log, str, print, pipeline_name='some_name')"
```

```python
pipe.dot_digraph()
```

![image](https://user-images.githubusercontent.com/1906276/107064180-175f3880-6790-11eb-87e0-5b75840a6f73.png)

# Tools

## iterize and iterate

```python
from lined import Line

pipe = Line(lambda x: x * 2, 
            lambda x: f"hello {x}")
pipe(1)
```

```none
'hello 2'
```

But what if you wanted to use the pipeline on a “stream” of data. The following wouldn’t work:

```python
try:
    pipe(iter([1,2,3]))
except TypeError as e:
    print(f"{type(e).__name__}: {e}")
```

```none
TypeError: unsupported operand type(s) for *: 'list_iterator' and 'int'
```

Remember that error: You’ll surely encounter it at some point.

The solution to it is (often): `iterize`, which transforms a function that is meant to be applied to a single object, into a function that is meant to be applied to an array, or any iterable of such objects.
(You might be familiar (if you use `numpy` for example) with the related concept of “vectorization”, or [array programming](https://en.wikipedia.org/wiki/Array_programming).)

```python
from lined import Line, iterize
from typing import Iterable

pipe = Line(iterize(lambda x: x * 2), 
            iterize(lambda x: f"hello {x}"))
iterable = pipe([1, 2, 3])
assert isinstance(iterable, Iterable)  # see that the result is an iterable
list(iterable)  # consume the iterable and gather it's items
```

```none
['hello 2', 'hello 4', 'hello 6']
```

Instead of just computing the string, say that the last step actually printed the string (called a “callback” function whose result was less important than it’s effect – like storing something, etc.).

```python
from lined import Line, iterize, iterate

pipe = Line(iterize(lambda x: x * 2), 
            iterize(lambda x: print(f"hello {x}")),
            )

for _ in pipe([1, 2, 3]):
    pass
```

```none
hello 2
hello 4
hello 6
```

It could be a bit awkward to have to “consume” the iterable to have it take effect.

Just doing a

```python
pipe([1, 2, 3])
```

to get those prints seems like a more natural way.

This is where you can use `iterate`. It basically “launches” that consuming loop for you.

```python
from lined import Line, iterize, iterate

pipe = Line(iterize(lambda x: x * 2), 
            iterize(lambda x: print(f"hello {x}")),
            iterate
            )

pipe([1, 2, 3])
```

```none
hello 2
hello 4
hello 6
```

# Ramblings

## Decorating

Toddlers write lines of code.
Grown-ups write functions. Plenty of them.

Why break lines of code into small functions? Where to start…

- It’s called modularity, and that’s good
- You can reuse functions (and no, copy/paste isn’t D.R.Y. –
  and if you don’t know what D.R.Y. is,
  [grow up](https://en.wikipedia.org/wiki/Don%27t_repeat_yourself!)).
- Because [7+-2](https://en.wikipedia.org/wiki/The_Magical_Number_Seven,_Plus_or_Minus_Two),
  a.k.a [chunking](https://en.wikipedia.org/wiki/Chunking_(psychology)) or Miller’s Law.
- You can [decorate](https://en.wikipedia.org/wiki/Python_syntax_and_semantics#Decorators)
  functions, not lines of code.

`lined` sets you up to take advantage of these goodies.

Note this line (currently 117) of lined/base.py , in the init of Line:

```none
self.funcs = tuple(map(fnode, self.funcs))
```

That is, every function is cast to with `fnode`.

`fnode` is:

```none
def fnode(func, name=None):
    return Fnode(func, name)
```

and `Fnode` is just a class that “transparently” wraps the function.
This is so that we can then use `Fnode` to do all kinds of things to the function
(without actually touching the function itself).

```none
@dataclass
class Fnode:
    func: Callable
    __name__: Optional[str] = None

def __post_init__(self):
    wraps(self.func)(self)
    self.__name__ = self.__name__ or func_name(self.func)

def __call__(self, *args, **kwargs):
    return self.func(*args, **kwargs)
```


# api.html.md

# API reference

| [`lined`](_autosummary/lined.html.md#module-lined)   | Making pipelines easily, and being able to visualize and diagnose them.   |
|-----------------------------------------------------------------------|---------------------------------------------------------------------------|


# _autosummary/lined.html.md

# lined

Making pipelines easily, and being able to visualize and diagnose them.

### Modules

| [`base`](_autosummary/lined.base.html.md#module-lined.base)       | The base objects of lined.                     |
|-------------------------------------------------------------------------------|------------------------------------------------|
| [`recipes`](_autosummary/lined.recipes.html.md#module-lined.recipes) | Recipes to demo uses of lined functionalities  |
| [`simple`](_autosummary/lined.simple.html.md#module-lined.simple)   | Simple lightweight utils                       |
| [`tools`](_autosummary/lined.tools.html.md#module-lined.tools)     | All kinds of useful tools to use in pipelines. |
| [`util`](_autosummary/lined.util.html.md#module-lined.util)       | Util functions                                 |


# _autosummary/lined.base.html.md

# lined.base

The base objects of lined.

### Functions

| `fnode`(func[, name, first_arg_position_only])                                                     |                                                                 |
|----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------|
| `inject_names_if_missing`(funcs)                                                                   |                                                                 |
| [`log_calls`](_autosummary/lined.base.html.md#lined.base.log_calls)(line[, logger, what_to_log])            | Log the calls of every step of a pipeline.                      |
| [`name_with_varkind_and_default_marker`](_autosummary/lined.base.html.md#lined.base.name_with_varkind_and_default_marker)(param)       | Returns a string representation for the Parameter object        |
| `normalize_func`(func)                                                                             |                                                                 |
| `stack`(\*funcs)                                                                                   |                                                                 |
| [`uniquize_funcs_names`](_autosummary/lined.base.html.md#lined.base.uniquize_funcs_names)(...[, suffic_counter_start]) | Check and make sure that the functions names are all different. |

### Classes

| `Conditions`()                                                                                  |                                                                          |
|-------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------|
| [`Configs`](_autosummary/lined.base.html.md#lined.base.Configs)                                        | A dict, whose keys can be access as if they were attributes.             |
| [`Digraph`](_autosummary/lined.base.html.md#lined.base.Digraph)([nodes_adjacent_to])                   | This class is experiemental and will probably move to meshed.            |
| [`Fnode`](_autosummary/lined.base.html.md#lined.base.Fnode)(func[, name, first_arg_position_only])   | A function wrapper to be used in pipelines.                              |
| `LayeredPipeline`(\*funcs[, pipeline_name])                                                     |                                                                          |
| `Line`(\*funcs[, pipeline_name, input_name, ...])                                               |                                                                          |
| [`LineParametrized`](_autosummary/lined.base.html.md#lined.base.LineParametrized)(default_conflict_method, ...) | A pipeline that exposes all inputs of all the functions of the pipeline. |
| [`LineSentineled`](_autosummary/lined.base.html.md#lined.base.LineSentineled)(\*funcs[, pipeline_name, ...])  | A pipeline that can be interrupted by a sentinel.                        |
| `NoSuchConfig`()                                                                                |                                                                          |
| `Pipeline`                                                                                      |                                                                          |
| [`Sentinel`](_autosummary/lined.base.html.md#lined.base.Sentinel)([val])                                | To make sentinels holding an optional value                              |
| [`SentineledPipeline`](_autosummary/lined.base.html.md#lined.base.SentineledPipeline)                             |                                                                          |

### *class* lined.base.Configs

Bases: [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

A dict, whose keys can be access as if they were attributes.
Also defaults to sentinel \_default when

```pycon
>>> s = Configs()
```

Write it as you do with attributes or dict keys,
get it as an attribute and a dict keys.

```pycon
>>> s.foo = 'bar'
>>> assert s.foo == 'bar'
>>> assert s['foo'] == 'bar'
>>> s['hello'] = 'world'
>>> assert s.hello == 'world'
>>> assert s['hello'] == 'world'
>>> hasattr(s, 'hello')
True
```

```pycon
>>> s['does not exist']
no_such_config
```

### *class* lined.base.Digraph(nodes_adjacent_to=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

This class is experiemental and will probably move to meshed.

### *class* lined.base.Fnode(func, name=None, first_arg_position_only=False)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A function wrapper to be used in pipelines.

```pycon
>>> import pickle
>>>
>>> Sig(pickle.dumps)
<Sig (obj, protocol=None, *, fix_imports=True, buffer_callback=None)>
>>> fn = Fnode(pickle.dumps)
>>> Sig(fn)
<Sig (obj, protocol=None, *, fix_imports=True, buffer_callback=None)>
```

The `first_arg_position_only=True` flag will set the first argument of the
Fnode instance signature to be POSITION_ONLY.
This is a useful normalization for inner nodes of a pipeline.

```pycon
>>> fn = Fnode(pickle.dumps, name='my_pickler', first_arg_position_only=True)
>>> Sig(fn)
<Sig (obj, /, protocol=None, *, fix_imports=True, buffer_callback=None)>
>>> unpickled_fn = pickle.loads(pickle.dumps(fn))
```

```pycon
>>> unpickled_fn
my_pickler(obj, /, protocol=None, *, fix_imports=True, buffer_callback=None)
```

### *class* lined.base.LineParametrized(default_conflict_method, strict, \*funcs, pipeline_name=None, input_name=None, output_name=None)

Bases: `Line`

A pipeline that exposes all inputs of all the functions of the pipeline.

For example, say you have two functions `f(a, b=1)` and `g(x, y=2)`.

`Line(f, g)` would be a function with `a` and `b` as your inputs.

On the other hand, `LineParametrized(f, g)` will give you control over `y`.

```pycon
>>> def add(a, b=0): return a + b
>>> def times(x, y=2): return x * y
>>> def exp(r, e=3):  return r ** e
>>> f = LineParametrized(add, times, exp)
>>> assert f(2) == 64  # as before
>>> assert f(2, 3) == 1000  # as before, but now you can do this...
>>> assert f(2, 3, y=1) == 125  # ((2 + 3) * 1) ** 3 == 125
>>> assert f(2, 3, e=1) == 10  # ((2 + 3) * 2) ** 1 == 10
>>> assert f(2, 3, y=3, e=1) == 15  # ((2 + 3) * 3) ** 1 == 15
>>> assert f(2, y=10, e=1) == 20  # (skipping b here! using default b=0) ((2 + 0) * 10) ** 1 == 20
```

```pycon
>>> from inspect import signature
>>> signature(f)
<Sig (a, b=0, *, y=2, e=3)>
```

Note that `y` and `e` are keyword-only arguments.
All arguments that are not from the first function will be keyword only
(except for the first argument of these functions, which do not appear at all
since they’re used as the “connecting arguments”).

Note in the above signature, that `x` and `r` are missing.
That’s because these are “connecting” arguments.
‘x’ comes from `add` and is fed to `times`.
`r` comes from `times` and is fed to `exp`.

```pycon
>>> print(f.dot_digraph_ascii())
        ┌─────┐  x   ┌───────┐  r   ┌─────┐
 a  ──▶ │ add │ ───▶ │ times │ ───▶ │ exp │ ──▶  output
        └─────┘      └───────┘      └─────┘
          ▲            ▲              ▲
          │            │              │
          │            │              │

          b=            y=            e=
```

```pycon
>>> print(f.dot_digraph_ascii(edge_kind='simple'))
        ┌─────┐     ┌───────┐     ┌─────┐
 a  ──▶ │ add │ ──▶ │ times │ ──▶ │ exp │ ──▶  output
        └─────┘     └───────┘     └─────┘
          ▲
          │
          │

          b=
```

```pycon
>>> print(f.dot_digraph_ascii(edge_kind='simple_on_edge'))
        ┌─────┐  x   ┌───────┐  r   ┌─────┐
 a  ──▶ │ add │ ───▶ │ times │ ───▶ │ exp │ ──▶  output
        └─────┘      └───────┘      └─────┘
          ▲
          │
          │

          b=
```

```pycon
>>> print(f.dot_digraph_ascii(edge_kind='to_args'))

                        x            r

                      │             │
                      │             │
                      ▼             ▼
        ┌─────┐     ┌───────┐     ┌─────┐
 a  ──▶ │ add │ ──▶ │ times │ ──▶ │ exp │ ──▶  output
        └─────┘     └───────┘     └─────┘
          ▲           ▲             ▲
          │           │             │
          │           │             │

          b=           y=           e=
```

### *class* lined.base.LineSentineled(\*funcs, pipeline_name=None, input_name=None, output_name=None)

Bases: `Line`

A pipeline that can be interrupted by a sentinel.

Sentinels are useful to interrupt the pipeline computation.

Say, for example, you know if the length of an input iterable divided by three is
1 or 2.
You wouldn’t want to divide by 0 or have a loop choke on an input that doesn’t
have a length.

So you do this:

```pycon
>>> pipe = LineSentineled(
...     lambda x: (hasattr(x, '__len__') and x) or Sentinel('no length'), # returns x if it has a length, and None if not
...     len,
...     lambda x: x % 3,
... )
>>> pipe([1,2,3,4])
1
>>> pipe(1)
Sentinel(val='no length')
>>> # which allows us to do things like:
>>> list(filter(Sentinel.this_is_not, map(pipe, [[1,2,3,4], None, 1, [1,2,3]])))
[1, 0]
```

### *class* lined.base.Sentinel(val=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

To make sentinels holding an optional value

### lined.base.SentineledPipeline

alias of [`LineSentineled`](_autosummary/lined.base.html.md#lined.base.LineSentineled)

### lined.base.log_calls(line, logger=<built-in function print>, what_to_log=<function \_call_signature>)

Log the calls of every step of a pipeline.

* **Parameters:**
  * **line** (`Line`) – A Line object
  * **logger** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)) – A callable that will be called on the output of what_to_log.
    Default is print.
  * **what_to_log** – A callable that will be called on (func, args, kwargs) to
    produce the data that will be pased on to logger.
    By default it will produce a string representation of the call.
* **Returns:**
  A pipeline that will log the calls made at every step

```pycon
>>> from math import log2
>>> pipe = Line(sum, log2, str)
>>> logged_pipe = log_calls(pipe)
>>> t = logged_pipe([1, 3, 4])
sum([1, 3, 4], )
log2(8, )
str(3.0, )
>>> t
'3.0'
```

A step whose function has no `__name__` is logged under the name of the step.

```pycon
>>> from functools import partial
>>> t = log_calls(Line(str, ("from_binary", partial(int, base=2))))(101)
str(101, )
from_binary('101', )
```

We’re using the `(logger=print, what_to_log=_call_signature)` default here,
but other pair can be useful in some situations.

For example, some of these calls may involve objects whose string representation
is no informative, or two large to be useful.
In this case, one could instead set `(logger, what_to_log)` to serialize the
calls and save in a DB or pickle files that could then be studied.

#### NOTE
This function logs all the calls.

If you want to log only some calls, you might want to use lined.tools.side_call
or `lined.tools.print_and_pass_on`.
You can also provide a custome `(logger, what_to_log)` pair that will do something
special according to the function (namely, log the call or not).

### lined.base.name_with_varkind_and_default_marker(param)

Returns a string representation for the Parameter object

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### lined.base.uniquize_funcs_names(named_funcs_obtained_from_funcs, suffic_counter_start=2)

Check and make sure that the functions names are all different. This is achieved by adding a suffix to
the duplicate names


# _autosummary/lined.recipes.html.md

# lined.recipes

Recipes to demo uses of lined functionalities

### Functions

| [`mk_transposer_to_array`](_autosummary/lined.recipes.html.md#lined.recipes.mk_transposer_to_array)([dtype])   | Make a transposer that transposes an iterable of `n` iterables of size `k` into an iterable of `k` arrays of size `n`.   |
|------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|

### lined.recipes.mk_transposer_to_array(dtype=None)

Make a transposer that transposes an iterable of `n` iterables of size `k`
into an iterable of `k` arrays of size `n`.

## Commented out to avoid CI choking on the absence of numpy
# >>> from numpy import array
# >>> transpose = mk_transposer_to_array(dtype=int)
# >>> transpose(iter([range(1,4), range(4, 7)]))
# # array([[1, 4],
# #        [2, 5],
# #        [3, 6]])


# _autosummary/lined.simple.html.md

# lined.simple

Simple lightweight utils

### Functions

| [`compose`](_autosummary/lined.simple.html.md#lined.simple.compose)(\*funcs)   |    |
|---------------------------------------------------------------------|----|
| `signature_from_first_and_last_func`(...)                           |    |

### Classes

| [`Pipe`](_autosummary/lined.simple.html.md#lined.simple.Pipe)(\*funcs, \*\*named_funcs)   | Simple function composition.   |
|-----------------------------------------------------------------------------------|--------------------------------|

### *class* lined.simple.Pipe(\*funcs, \*\*named_funcs)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Simple function composition. That is, gives you a callable that implements input -> f_1 -> … -> f_n -> output.

```pycon
>>> def foo(a, b=2):
...     return a + b
>>> f = Pipe(foo, lambda x: print(f"x: {x}"))
>>> f(3)
x: 5
```

You can name functions, but this would just be for documentation purposes.
The names are completely ignored.

```pycon
>>> g = Pipe(
...     add_numbers = lambda x, y: x + y,
...     multiply_by_2 = lambda x: x * 2,
...     stringify = str
... )
>>> g(2, 3)
'10'
```

### Notes

- Pipe instances don’t have a \_\_name_\_ etc. So some expectations of normal functions are not met.
- Pipe instance are pickalable (as long as the functions that compose them are)

### lined.simple.compose(\*funcs)

* **Parameters:**
  **funcs**
* **Returns:**

```pycon
>>> def foo(a, b=2):
...     return a + b
>>> f = compose(foo, lambda x: print(f"x: {x}"))
>>> f(3)
x: 5
```

### Notes

- composed functions are normal functions (have a \_\_name_\_ etc.) but are not pickalable. See Pipe for that.


# _autosummary/lined.tools.html.md

# lined.tools

All kinds of useful tools to use in pipelines.

### Functions

| `add_name`(obj[, name])                                                                            |                                                                                                                                                                         |
|----------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`append_output_to_input`](_autosummary/lined.tools.html.md#lined.tools.append_output_to_input)(func[, appender])          | Decorator that makes the function into a function returning its input with output                                                                                       |
| [`apply_to_single_item`](_autosummary/lined.tools.html.md#lined.tools.apply_to_single_item)(func, item_idx)              | Get a version of func that applies itself to only the item_idx-th element of the input, leaving the rest untouched.                                                     |
| [`blind`](_autosummary/lined.tools.html.md#lined.tools.blind)(x, output)                                  | Takes one argument, and returns it as is.                                                                                                                               |
| [`call`](_autosummary/lined.tools.html.md#lined.tools.call)(func)                                        | Just call the input function with not arguments.                                                                                                                        |
| [`check_sorted_during_iteration`](_autosummary/lined.tools.html.md#lined.tools.check_sorted_during_iteration)(iterable[, ...])    | Wrap an iterable so that ordering of the elements is checked at runtime.                                                                                                |
| [`consume_until_error`](_autosummary/lined.tools.html.md#lined.tools.consume_until_error)(iterable[, caught_errors])    | Iterable that will simply exit with out error if one of the caught errors occurs.                                                                                       |
| [`deiterize`](_autosummary/lined.tools.html.md#lined.tools.deiterize)(func)                                   | The inverse of iterize.                                                                                                                                                 |
| [`del_fields`](_autosummary/lined.tools.html.md#lined.tools.del_fields)(d, fields)                             | Returns the same mapping, but with specified fields removed.                                                                                                            |
| [`dictify`](_autosummary/lined.tools.html.md#lined.tools.dictify)(func[, copy_dict, name])                  | Makes a version of the input func that should be called on dictionaries and will return dictionaries.                                                                   |
| [`enumerate_groups`](_autosummary/lined.tools.html.md#lined.tools.enumerate_groups)(iterable[, key, start])          | Get enumeration of groups during a groupby call.                                                                                                                        |
| [`expanded_args`](_autosummary/lined.tools.html.md#lined.tools.expanded_args)(func)                               | Make's a func(\*args) function out of a func(args) one.                                                                                                                 |
| `extra_wraps`(func[, name, doc_prefix])                                                            |                                                                                                                                                                         |
| [`functioncaller`](_autosummary/lined.tools.html.md#lined.tools.functioncaller)(\*args, \*\*kwargs)                | Call a function given positional and keyword arguments.                                                                                                                 |
| [`generator_version`](_autosummary/lined.tools.html.md#lined.tools.generator_version)(func[, name])                   | From an Input->Ouput function, makes a Iterator[Input]->Itertor[Output] Some call this "vectorization", but it's not really a vector, but an iterable, thus the name.   |
| [`identity`](_autosummary/lined.tools.html.md#lined.tools.identity)(x)                                       | Takes one argument, and returns it as is                                                                                                                                |
| [`if_then_else`](_autosummary/lined.tools.html.md#lined.tools.if_then_else)(x[, if_func, then_func, else_func])  | Implement the if-then-else logic as a function.                                                                                                                         |
| `is_a_str`(x)                                                                                      |                                                                                                                                                                         |
| `is_not_iterable_or_is_a_str`(x)                                                                   |                                                                                                                                                                         |
| [`items`](_autosummary/lined.tools.html.md#lined.tools.items)(mapping)                                    | Get an items generator from a mapping                                                                                                                                   |
| [`iterate`](_autosummary/lined.tools.html.md#lined.tools.iterate)(iterable)                                 | Just iterate through a iterable Use this to "consume" or "run" an iterator automatically.                                                                               |
| [`iterize`](_autosummary/lined.tools.html.md#lined.tools.iterize)(func[, name])                             | From an Input->Ouput function, makes a Iterator[Input]->Itertor[Output] Some call this "vectorization", but it's not really a vector, but an iterable, thus the name.   |
| [`keys_extractor`](_autosummary/lined.tools.html.md#lined.tools.keys_extractor)(keys)                              | Deprecated: Use operator.itemgetter(\*keys) instead.                                                                                                                    |
| `make_it_a_tuple`(x)                                                                               |                                                                                                                                                                         |
| [`map_star`](_autosummary/lined.tools.html.md#lined.tools.map_star)(func)                                    | Make a func(args) function out of a func(\*args) o.                                                                                                                     |
| `mk_filter`([filter_func])                                                                         |                                                                                                                                                                         |
| `mywraps`(func[, name, doc_prefix])                                                                |                                                                                                                                                                         |
| [`negate`](_autosummary/lined.tools.html.md#lined.tools.negate)(func)                                      | Get a negated version of a function                                                                                                                                     |
| [`pairwise`](_autosummary/lined.tools.html.md#lined.tools.pairwise)(iterable)                                | Yield sliding window pairs                                                                                                                                              |
| [`raise_`](_autosummary/lined.tools.html.md#lined.tools.raise_)(exception)                                 | raises the given exception (instance or callable that returns one) Meant to be hooked to the out put of a function that returns an exception or a command to raise one. |
| [`raise_exception`](_autosummary/lined.tools.html.md#lined.tools.raise_exception)(exception, \*args, \*\*kwargs)    | Raise an exception (from an exception instance, or a callable that makes one                                                                                            |
| [`return_instead_of_raising_exceptions`](_autosummary/lined.tools.html.md#lined.tools.return_instead_of_raising_exceptions)([func, ...]) | Make a function return its exceptions instead of raising them.                                                                                                          |
| [`side_call`](_autosummary/lined.tools.html.md#lined.tools.side_call)(x, callback)                            | Identity function that calls a callaback function before returning the input as is (unless the input is mutable and the callback changes it).                           |
| [`singularize_arg_input`](_autosummary/lined.tools.html.md#lined.tools.singularize_arg_input)(func)                       | Make a func(args) function out of a func(\*args) o.                                                                                                                     |
| [`tail_io`](_autosummary/lined.tools.html.md#lined.tools.tail_io)(func)                                     | Will apply function only to the tail of tuple inputs, still passing the header on.                                                                                      |
| [`valmap`](_autosummary/lined.tools.html.md#lined.tools.valmap)(d, func[, copy_dict])                      | Apply func to the values of a shallow copy of d, unless copy_dict=False, in which case, it will be applied to the input dict itself.                                    |
| [`with_cursor`](_autosummary/lined.tools.html.md#lined.tools.with_cursor)(func[, start, step])                  | Decorator a function so it enumerates the number of calls.                                                                                                              |
| [`wrap_first_arg_in_list`](_autosummary/lined.tools.html.md#lined.tools.wrap_first_arg_in_list)(func)                      | Takes a func(X,...) function and returns a func([X],...) function.                                                                                                      |

### Classes

| [`Command`](_autosummary/lined.tools.html.md#lined.tools.Command)(func, \*args, \*\*kwargs)     | Make a no-input callable that will execute a specific function call.          |
|----------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
| [`CommandIter`](_autosummary/lined.tools.html.md#lined.tools.CommandIter)(func, \*args, \*\*kwargs) | An infinite iterator that returns the results of a Command called repeatedly. |
| [`Enumerate`](_autosummary/lined.tools.html.md#lined.tools.Enumerate)(func[, start, step])        | Decorator a function so it enumerates the number of calls.                    |

### Exceptions

| [`ItemsNotSorted`](_autosummary/lined.tools.html.md#lined.tools.ItemsNotSorted)   | Use to indicate that two consecutive items where not in the expected order   |
|-------------------------------------------------------------------|------------------------------------------------------------------------------|

### *class* lined.tools.Command(func, \*args, \*\*kwargs)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Make a no-input callable that will execute a specific function call.

```pycon
>>> command = Command(sum, [1, 2, 3])
>>> command()
6
>>> command = Command(print, 'hello', 'world', sep=', ')
>>> command()
hello, world
```

Note that the same can be achieved with
`partial(func, *args, **kwargs)`.

```pycon
>>> from operator import methodcaller
>>> from functools import partial
>>> def mk_command(func, *args, **kwargs):
...     return partial(methodcaller('__call__', *args, **kwargs), func)
>>> command = mk_command(print, 'hello', 'world', sep=', ')
>>> command()
hello, world
```

See: [https://en.wikipedia.org/wiki/Command_pattern](https://en.wikipedia.org/wiki/Command_pattern)

### *class* lined.tools.CommandIter(func, \*args, \*\*kwargs)

Bases: [`Command`](_autosummary/lined.tools.html.md#lined.tools.Command)

An infinite iterator that returns the results of a Command called repeatedly.

Might become deprecated:
Use `iter(partial(func, *args, **kwargs), object())` instead.

```pycon
>>> from random import uniform
>>> from itertools import islice
>>> it = CommandIter(uniform, 0, 10)
>>> rand_nums = list(islice(it, 4))
>>> assert len(rand_nums) == 4
>>> rand_nums
[4.48171445690221, 7.466083642212892, 0.24120342781796422, 3.694956861724484]
```

### *class* lined.tools.Enumerate(func, start=0, step=1)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Decorator a function so it enumerates the number of calls.
Or in general, returns (cursor, func(x)) instead of just func(x),
where the start and step of the cursor can
be defined (default is start=0 and step=1)

```pycon
>>> def foo(x):
...    return x * 2
>>> new_foo = Enumerate(foo)
>>> new_foo('ha')
(0, 'haha')
>>> new_foo('ho')
(1, 'hoho')
>>> enum_foo_with_step = Enumerate(foo, start=3, step=7)
>>> enum_foo_with_step('z')
(3, 'zz')
>>> enum_foo_with_step(11)
(10, 22)
```

### *exception* lined.tools.ItemsNotSorted

Bases: [`RuntimeError`](https://docs.python.org/3/builtins/exceptions.html#RuntimeError)

Use to indicate that two consecutive items where not in the expected
order

### lined.tools.append_output_to_input(func, appender=<function <lambda>>)

Decorator that makes the function into a function returning its input with output

┌─────────────┐
│    input    │
└─────────────┘

> │
> ▼

┌─────────────┐
│    func     │
└─────────────┘

> │
> ▼

┌─────────────────┐
│ (input, output) │
└─────────────────┘

```pycon
>>> func = lambda x: f"hello {x}"
>>> func('world')
'hello world'
>>> new_func = append_output_to_input(func)
>>> new_func('world')
('world', 'hello world')
```

### lined.tools.apply_to_single_item(func, item_idx)

Get a version of func that applies itself to only the item_idx-th
element of the input,
leaving the rest untouched.

That is, apply_to_single_item(func, 2), for example, is a new_func such that

```text
new_func([a, b, c, d, e]) == [a, b, func(c), d, e]
```

* **Parameters:**
  * **func** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)) – A function to apply to a single element of an iterable (that
    has a […])
  * **item_idx** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – The particular item index to apply function to
* **Returns:**

```pycon
>>> apply_to_second_item = apply_to_single_item(
...     func=lambda x: x * 10, item_idx=1)
>>> apply_to_second_item([1, 2, 3, 4])
(1, 20, 2, 3, 4)
```

### lined.tools.blind(x, output)

Takes one argument, and returns it as is.
The output is meant to be bound by currying (functools.partial)

```pycon
>>> true_no_matter_what = partial(blind, output=True)
>>> false_no_matter_what = partial(blind, output=False)
>>> true_no_matter_what(42)
True
>>> false_no_matter_what(42)
False
```

### lined.tools.call(func)

Just call the input function with not arguments.

Equivalent to `functioncaller()`

```pycon
>>> from lined import Line
>>> from functools import partial
>>>
>>> line = Line(lambda x: partial(print, f"{x*3=}"), call)
>>> line(14)
x*3=42
```

### lined.tools.cast_to_tuple_if_non_iterable_or_a_string(x, \*, if_func=<function is_not_iterable_or_is_a_str>, then_func=<function make_it_a_tuple>, else_func=<function identity>)

Implement the if-then-else logic as a function.

```pycon
>>> if_then_else(
...     'world',
...     if_func=lambda x: x == 'world',
...     then_func="hello {}".format,
...     else_func=lambda x: x * 2)
'hello world'
>>> if_then_else('bora', if_func=lambda x: x == 'world',
... then_func="hello{}".format, else_func=lambda x: x * 2)
'borabora'
```

Really, it’s meant to be curried to make functional components.
For example, to make a function that ensures that a string is
encapsulated in a tuple, we could do this:

```pycon
>>> def is_a_str(x): return isinstance(x, str)
>>> def make_it_a_tuple(x): return tuple([x])
>>>
>>> ensure_tuple_if_string = partial(
...     if_then_else,
...     if_func=is_a_str,
...     then_func=make_it_a_tuple
... )
>>> ensure_tuple_if_string('a string')
('a string',)
>>> ensure_tuple_if_string(['a', 'list'])  # not a string so returned as is
['a', 'list']
```

### lined.tools.cast_to_tuple_if_string(x, \*, if_func=<function is_a_str>, then_func=<function make_it_a_tuple>, else_func=<function identity>)

Implement the if-then-else logic as a function.

```pycon
>>> if_then_else(
...     'world',
...     if_func=lambda x: x == 'world',
...     then_func="hello {}".format,
...     else_func=lambda x: x * 2)
'hello world'
>>> if_then_else('bora', if_func=lambda x: x == 'world',
... then_func="hello{}".format, else_func=lambda x: x * 2)
'borabora'
```

Really, it’s meant to be curried to make functional components.
For example, to make a function that ensures that a string is
encapsulated in a tuple, we could do this:

```pycon
>>> def is_a_str(x): return isinstance(x, str)
>>> def make_it_a_tuple(x): return tuple([x])
>>>
>>> ensure_tuple_if_string = partial(
...     if_then_else,
...     if_func=is_a_str,
...     then_func=make_it_a_tuple
... )
>>> ensure_tuple_if_string('a string')
('a string',)
>>> ensure_tuple_if_string(['a', 'list'])  # not a string so returned as is
['a', 'list']
```

### lined.tools.check_sorted_during_iteration(iterable, key=<built-in function le>, not_sorted_callback=<lined.tools.Command object>)

Wrap an iterable so that ordering of the elements is checked at runtime.

* **Parameters:**
  * **iterable** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)) – Iterable to consume
  * **key** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`bool`](https://docs.python.org/3/builtins/functions.html#bool)]) – The function that defines what it means to be sorted.
    Could be a Any->bool function, which will act like the key argument
    of builtin sorted for example.
    Could also be an explicit (element, next_element)->bool function that
    returns True iff in the right order
  * **not_sorted_callback** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`BaseException`](https://docs.python.org/3/builtins/exceptions.html#BaseException)) – 

    The function to call when two consecutive
    elements are not sorted. For example:
    - raising an error (the default)
    - logging the information, and skiping the offending element (or not)
* **Return type:**
  [`Generator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Generator)
* **Returns:**
  A generator consuming the input iterable

```pycon
>>> list(check_sorted_during_iteration(iter([1, 2, 3, 4])))
[1, 2, 3, 4]
```

```pycon
>>> try:
...     for i, x in enumerate(
...             check_sorted_during_iteration([2, 4, 3, 6]), 1):
...         print(x)
... except ItemsNotSorted:
...     print(
...         f"ItemsNotSorted after {i} element (whose value was {x})")
...     print(
...         "----> Normally, here, you'd put exception handling code")
...
2
4
ItemsNotSorted after 2 element (whose value was 4)
----> Normally, here, you'd put exception handling code
```

Now, mind you, you have total control over what sorted means.
For example, to define it as strict

```pycon
>>> comp = lambda x, y: x > y  # in real life, use operator.gt
>>> list(check_sorted_during_iteration(iter([4, 3, 2, 1]), key=comp))
[4, 3, 2, 1]
```

Now for a more complex example.
First we’ll define a function that will consume the iterable until an
error occurs, returning the elements consumed.

```pycon
>>> from lined.tools import consume_until_error
>>> from lined.simple import Pipe
>>> consume = Pipe(check_sorted_during_iteration, consume_until_error, list)
```

```pycon
>>> iterable = ['a', 'ba', 'cba', 'cba', 'back', 'bacca']
>>> consume(iterable, lambda x, y: x < y)  # compare with strict <
['a', 'ba', 'cba']
>>> consume(iterable, len)  # compare based on the length
['a', 'ba', 'cba', 'cba', 'back', 'bacca']
>>> consume(iterable, lambda x: x[0])  # compare based on first letter only
['a', 'ba', 'cba', 'cba']
>>> # compare based on whether the previous element is a subset of the next:
>>> consume(iterable, lambda x, y: set(x).issubset(y))
['a', 'ba', 'cba', 'cba', 'back']
```

### lined.tools.consume_until_error(iterable, caught_errors=(<class 'Exception'>, ))

Iterable that will simply exit with out error if one of the caught
errors occurs.

```pycon
>>> list(consume_until_error(map(lambda x: 1 / x, [4, 2, 1, 0, -1])))
[0.25, 0.5, 1.0]
```

### lined.tools.deiterize(func)

The inverse of iterize.
Takes an “iterized” (a.k.a. “vectorized”) function (i.e. a function that
works on iterables), and
That is, takes a func(X,…) function and returns a next(iter(func([X],
…))) function.

### lined.tools.del_fields(d, fields)

Returns the same mapping, but with specified fields removed.
Intended to be applied to a stream of Mappings, using partial to fix fields

```pycon
>>> d = [{'a': 1, 'b': 2}, {'a': 11, 'c': 3}]
>>> list(map(partial(del_fields, fields=['a']), d))
[{'b': 2}, {'c': 3}]
```

### lined.tools.dictify(func, copy_dict=True, name=None)

Makes a version of the input func that should be called on dictionaries and will
return dictionaries. The function will be applied to the values of a shallow
copy of the dict, unless copy_dict=False, in which case,
it will be applied to the input dict itself.

`dictify` is a partial of `valmap`

```pycon
>>> mult_by_10 = lambda x: x * 10
>>> f = dictify(mult_by_10)
>>> d = {'a': 2, 'b': 3}
>>> f(d)
{'a': 20, 'b': 30}
>>> d  # see that d unchanged
{'a': 2, 'b': 3}
>>> f = dictify(mult_by_10, copy_dict=False)  # but if we ask for it
>>> f(d)
{'a': 20, 'b': 30}
>>> # we still get a (transformed) dict in the output, but it's the same dict changed
>>> d  # now d itself changed
{'a': 20, 'b': 30}
```

### lined.tools.enumerate_groups(iterable, key=None, start=0)

Get enumeration of groups during a groupby call.

* **Parameters:**
  * **iterable** – An iterable
  * **key** – The key to use in the groupby logic
  * **start** – Where to start the enumeration (default is 0)
* **Returns:**
  A generator of (group_idx, group, item) triples

```pycon
>>> iterable = [0, 0, 0, 2, 5, 7, 8, 0, 0, 9, 3, 1]
>>> assert list(enumerate_groups(iterable, key=lambda x: x > 0)) == [
...  (0, False, 0),
...  (0, False, 0),
...  (0, False, 0),
...  (1, True, 2),
...  (1, True, 5),
...  (1, True, 7),
...  (1, True, 8),
...  (2, False, 0),
...  (2, False, 0),
...  (3, True, 9),
...  (3, True, 3),
...  (3, True, 1),
...  ]
```

### lined.tools.expanded_args(func)

Make’s a func(\*args) function out of a func(args) one.
In a way, the opposite of map_star.

```pycon
>>> sum([1,2,3,4])
10
>>> mysum = expanded_args(sum)
>>> mysum(1, 2, 3, 4)
10
```

### lined.tools.false_no_matter_what(x, `*`, output=False)

Takes one argument, and returns it as is.
The output is meant to be bound by currying (functools.partial)

```pycon
>>> true_no_matter_what = partial(blind, output=True)
>>> false_no_matter_what = partial(blind, output=False)
>>> true_no_matter_what(42)
True
>>> false_no_matter_what(42)
False
```

### lined.tools.functioncaller(\*args, \*\*kwargs)

Call a function given positional and keyword arguments.

```pycon
>>> import operator
>>> import functools
>>> from lined import Pipe
>>> f = Pipe(
...     functools.partial(getattr, operator),  # get an operator func by name
...     functioncaller(49, 7)  # apply it to 49 and 7
... )
>>> f('add')
56
>>> f('sub')
42
```

#### NOTE
functioncaller just returns

`operator.methodcaller('__call__', *args, **kwargs)`.

### lined.tools.generator_version(func, name=None)

From an Input->Ouput function, makes a Iterator[Input]->Itertor[Output]
Some call this “vectorization”, but it’s not really a vector, but an
iterable, thus the name.

`iterize` is a partial of `map`.

```pycon
>>> f = lambda x: x * 10
>>> f(2)
20
>>> iterized_f = iterize(f)
>>> list(iterized_f(iter([1,2,3])))
[10, 20, 30]
```

Consider the following pipeline:

```pycon
>>> from lined import Pipe
>>>
>>> pipe = Pipe(lambda x: x * 2,
...                 lambda x: f"hello {x}")
>>> pipe(1)
'hello 2'
```

But what if you wanted to use the pipeline on a “stream” of data. The
following wouldn’t work:

```pycon
>>> try:
...     pipe(iter([1,2,3]))
... except TypeError as e:
...     print(f"{type(e).__name__}: {e}")
...
...
TypeError: unsupported operand type(s) for *: 'list_iterator' and 'int'
```

Remember that error: You’ll surely encounter it at some point.

The solution to it is (often): `iterize`,
which transforms a function that is meant to be applied to a single object,
into a function that is meant to be applied to an array, or any iterable
of such objects.
(You might be familiar (if you use `numpy` for example) with the related
concept of “vectorization”,
or [array programming](https://en.wikipedia.org/wiki/Array_programming).)

```pycon
>>> from lined import Pipe, iterize
>>> from typing import Iterable
>>>
>>> pipe = Pipe(iterize(lambda x: x * 2),
...                 iterize(lambda x: f"hello {x}"))
>>> iterable = pipe([1, 2, 3])
>>> # see that the result is an iterable
>>> assert isinstance(iterable, Iterable)
>>> list(iterable)  # consume the iterable and gather it's items
['hello 2', 'hello 4', 'hello 6']
```

### lined.tools.identity(x)

Takes one argument, and returns it as is

### lined.tools.if_then_else(x, if_func=functools.partial(<function blind>, output=True), then_func=<function identity>, else_func=<function identity>)

Implement the if-then-else logic as a function.

```pycon
>>> if_then_else(
...     'world',
...     if_func=lambda x: x == 'world',
...     then_func="hello {}".format,
...     else_func=lambda x: x * 2)
'hello world'
>>> if_then_else('bora', if_func=lambda x: x == 'world',
... then_func="hello{}".format, else_func=lambda x: x * 2)
'borabora'
```

Really, it’s meant to be curried to make functional components.
For example, to make a function that ensures that a string is
encapsulated in a tuple, we could do this:

```pycon
>>> def is_a_str(x): return isinstance(x, str)
>>> def make_it_a_tuple(x): return tuple([x])
>>>
>>> ensure_tuple_if_string = partial(
...     if_then_else,
...     if_func=is_a_str,
...     then_func=make_it_a_tuple
... )
>>> ensure_tuple_if_string('a string')
('a string',)
>>> ensure_tuple_if_string(['a', 'list'])  # not a string so returned as is
['a', 'list']
```

### lined.tools.items(mapping)

Get an items generator from a mapping

### lined.tools.iterate(iterable)

Just iterate through a iterable
Use this to “consume” or “run” an iterator automatically.

For example, consider the following:

```pycon
>>> from lined import Pipe, iterize, iterate
>>> pipe = Pipe(
...     iterize(lambda x: x * 2),
...     iterize(lambda x: print(f"hello {x}")),
... )
>>>
>>> for _ in pipe([1, 2, 3]):
...     pass
hello 2
hello 4
hello 6
```

It could be a bit awkward to have to “consume” the iterable to have it
take effect.
Just calling  `pipe([1, 2, 3])` to get those prints seems like a more
natural way.
This is where you can use `iterate`. It basically “launches” that
consuming loop for you.

```pycon
>>> pipe = Pipe(
...     iterize(lambda x: x * 2),
...     iterize(lambda x: print(f"hello {x}")),
...     iterate
... )
>>>
>>> pipe([1, 2, 3])
hello 2
hello 4
hello 6
```

### lined.tools.iterize(func, name=None)

From an Input->Ouput function, makes a Iterator[Input]->Itertor[Output]
Some call this “vectorization”, but it’s not really a vector, but an
iterable, thus the name.

`iterize` is a partial of `map`.

```pycon
>>> f = lambda x: x * 10
>>> f(2)
20
>>> iterized_f = iterize(f)
>>> list(iterized_f(iter([1,2,3])))
[10, 20, 30]
```

Consider the following pipeline:

```pycon
>>> from lined import Pipe
>>>
>>> pipe = Pipe(lambda x: x * 2,
...                 lambda x: f"hello {x}")
>>> pipe(1)
'hello 2'
```

But what if you wanted to use the pipeline on a “stream” of data. The
following wouldn’t work:

```pycon
>>> try:
...     pipe(iter([1,2,3]))
... except TypeError as e:
...     print(f"{type(e).__name__}: {e}")
...
...
TypeError: unsupported operand type(s) for *: 'list_iterator' and 'int'
```

Remember that error: You’ll surely encounter it at some point.

The solution to it is (often): `iterize`,
which transforms a function that is meant to be applied to a single object,
into a function that is meant to be applied to an array, or any iterable
of such objects.
(You might be familiar (if you use `numpy` for example) with the related
concept of “vectorization”,
or [array programming](https://en.wikipedia.org/wiki/Array_programming).)

```pycon
>>> from lined import Pipe, iterize
>>> from typing import Iterable
>>>
>>> pipe = Pipe(iterize(lambda x: x * 2),
...                 iterize(lambda x: f"hello {x}"))
>>> iterable = pipe([1, 2, 3])
>>> # see that the result is an iterable
>>> assert isinstance(iterable, Iterable)
>>> list(iterable)  # consume the iterable and gather it's items
['hello 2', 'hello 4', 'hello 6']
```

### lined.tools.keys_extractor(keys)

Deprecated: Use operator.itemgetter(\*keys) instead.

### lined.tools.map_star(func)

Make a func(args) function out of a func(\*args) o.
Also known as singularize_arg_input.
In a way, the opposite of map_starexpanded_args.

```pycon
>>> def foo(a, b):
...     return a + b
>>> singularized_foo = map_star(foo)
>>> singularized_foo((2, 3))
5
>>> assert singularized_foo([2, 3]) == singularized_foo({2, 3}) == foo(2, 3)
```

### lined.tools.negate(func)

Get a negated version of a function

Will return a function with
the same signature, but whose output is negated (that is, it calls the original
function getting the `output` but instead of returning it,
it returns `not output`.

```pycon
>>> sum([1, 2, 3])
6
>>> sum([-2, 2])
0
>>> sum_is_zero = negate(sum)
>>> sum_is_zero([1, 2, 3])
False
>>> sum_is_zero([-2, 2])
True
```

### lined.tools.pairwise(iterable)

Yield sliding window pairs

```pycon
>>> list(pairwise([1, 2, 3, 4]))
[(1, 2), (2, 3), (3, 4)]
```

### lined.tools.print_and_pass_on(x, \*, callback=<built-in function print>)

Passes input through to output, but prints before outputing

### lined.tools.raise_(exception)

raises the given exception (instance or callable that returns one)
Meant to be hooked to the out put of a function that returns an exception or a
command to raise one.

### lined.tools.raise_exception(exception, \*args, \*\*kwargs)

Raise an exception (from an exception instance, or a callable that
makes one

### lined.tools.return_instead_of_raising_exceptions(func=None, \*, exceptions=(<class 'Exception'>, ))

Make a function return its exceptions instead of raising them.

```pycon
>>> def foo(x, y):
...     return x / y
>>> f = return_instead_of_raising_exceptions(foo)
>>> f(6, 2)
3.0
>>> f(1,0)  # note that this doesn't raise, but returns the exception (instance)
ZeroDivisionError('division by zero')
```

* **Parameters:**
  * **func** – The function to transform.
  * **exceptions** – The exceptions to handle
    Default is Exception (letting other BaseException instances like
    KeyboardInterrupt still be raised). If you need more exceptions, or less
    exceptions to be handled, enter them here.
* **Returns:**

### lined.tools.side_call(x, callback)

Identity function that calls a callaback function before returning the
input as is (unless the input is mutable and the callback changes it).

```pycon
>>> from lined import Pipe
>>> add2 = lambda x: x + 2
>>> add2(40)
42
>>> from functools import partial
>>> logger = partial(side_call, callback=lambda x: print(f"input is {x}"))
>>> logged_add2 = Pipe(logger, add2)
>>> logged_add2(40)
input is 40
42
```

### lined.tools.singularize_arg_input(func)

Make a func(args) function out of a func(\*args) o.
Also known as singularize_arg_input.
In a way, the opposite of map_starexpanded_args.

```pycon
>>> def foo(a, b):
...     return a + b
>>> singularized_foo = map_star(foo)
>>> singularized_foo((2, 3))
5
>>> assert singularized_foo([2, 3]) == singularized_foo({2, 3}) == foo(2, 3)
```

### lined.tools.tail_io(func)

Will apply function only to the tail of tuple inputs, still passing
the header on.
That is, from a `x -> func(x)` function, you get a `(\*header, x) -> (
\*header, func(x))` function.

```pycon
>>> def foo(x):
...    return x * 2
>>>
>>> foo('boo')
'booboo'
>>> new_foo = tail_io(foo)
>>> new_foo((7, 'boo'))
(7, 'booboo')
>>> new_foo(('all', 'items', 'but', 'the', 'last', 'are', 'just',
...          'passed', 'on', 'boo'))
('all', 'items', 'but', 'the', 'last', 'are', 'just', 'passed', 'on', 'booboo')
```

### lined.tools.true_no_matter_what(x, `*`, output=True)

Takes one argument, and returns it as is.
The output is meant to be bound by currying (functools.partial)

```pycon
>>> true_no_matter_what = partial(blind, output=True)
>>> false_no_matter_what = partial(blind, output=False)
>>> true_no_matter_what(42)
True
>>> false_no_matter_what(42)
False
```

### lined.tools.valmap(d, func, copy_dict=True)

Apply func to the values of a shallow copy of d, unless copy_dict=False,
in which case, it will be applied to the input dict itself.

```pycon
>>> d = {'a': 2, 'b': 3}
>>> valmap(d, lambda x: x * 10)
{'a': 20, 'b': 30}
>>> d  # see that d unchanged
{'a': 2, 'b': 3}
>>> valmap(d, lambda x: x * 10, copy_dict=False)  # but if we ask for it
{'a': 20, 'b': 30}
>>> # we still get a (transformed) dict in the output, but it's the same dict changed
>>> d  # now d itself changed
{'a': 20, 'b': 30}
```

### lined.tools.with_cursor(func, start=0, step=1)

Decorator a function so it enumerates the number of calls.
Or in general, returns (cursor, func(x)) instead of just func(x),
where the start and step of the cursor can
be defined (default is start=0 and step=1)

```pycon
>>> def foo(x):
...    return x * 2
>>> new_foo = with_cursor(foo)
>>> new_foo('ha')
(0, 'haha')
>>> new_foo('ho')
(1, 'hoho')
>>> enum_foo_with_step = with_cursor(foo, start=3, step=7)
>>> enum_foo_with_step('z')
(3, 'zz')
>>> enum_foo_with_step(11)
(10, 22)
```

### lined.tools.wrap_first_arg_in_list(func)

Takes a func(X,…) function and returns a func([X],…) function.


# _autosummary/lined.util.html.md

# lined.util

Util functions

### Functions

| `clean`(varStr)                                                                          |                                                                                                                      |
|------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------|
| [`dot_to_ascii`](_autosummary/lined.util.html.md#lined.util.dot_to_ascii)(dot[, fancy])              | Convert a dot string to an ascii rendering of the diagram.                                                           |
| [`ensure_numerical_keys`](_autosummary/lined.util.html.md#lined.util.ensure_numerical_keys)(k[, names])       | Returns a numerical version of the input key.                                                                        |
| [`func_name`](_autosummary/lined.util.html.md#lined.util.func_name)(func)                         | The func._\_name_\_ of a callable func, or makes and returns one if that fails.                                      |
| [`incremental_str_maker`](_autosummary/lined.util.html.md#lined.util.incremental_str_maker)([str_format])     | Make a function that will produce a (incrementally) new string at every call.                                        |
| `make_method`(desc, obj, obj_type)                                                       |                                                                                                                      |
| [`mro_items`](_autosummary/lined.util.html.md#lined.util.mro_items)(type_obj)                     | Takes a type and returns an iterator over all class variables throughout the type hierarchy (respecting the MRO).    |
| [`n_required_args`](_autosummary/lined.util.html.md#lined.util.n_required_args)(func)                   | Number of required arguments.                                                                                        |
| `name_to_id`(s[, repl_str])                                                              |                                                                                                                      |
| `param_is_required`(param)                                                               |                                                                                                                      |
| [`partial_plus`](_autosummary/lined.util.html.md#lined.util.partial_plus)(func, \*args, \*\*kwargs)  | Like partial, but with the ability to add 'normal function' stuff (name, doc) to the curried function.               |
| [`signature_from_first_and_last_func`](_autosummary/lined.util.html.md#lined.util.signature_from_first_and_last_func)(...) | Returns a signature using the first_func for it's params and last_func for return annotations, both only if possible |
| `unnamed_func_name`()                                                                    |                                                                                                                      |
| `unnamed_pipeline`()                                                                     |                                                                                                                      |

### Classes

| [`CachedInstancePartial`](_autosummary/lined.util.html.md#lined.util.CachedInstancePartial)   | The `CachedInstancePartial` is virtually the same as `InstancePartial`, adding support for method-usage to `functools.partial`, except that upon first access, it caches the bound method on the associated object, speeding it up for future accesses, and bringing the method call overhead to about the same as non-`partial` methods.   |
|--------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|

### *class* lined.util.CachedInstancePartial

Bases: `partial`

The `CachedInstancePartial` is virtually the same as
`InstancePartial`, adding support for method-usage to
`functools.partial`, except that upon first access, it
caches the bound method on the associated object, speeding it up
for future accesses, and bringing the method call overhead to
about the same as non-`partial` methods.

See the `InstancePartial` docstring for more details.

### lined.util.dot_to_ascii(dot, fancy=True)

Convert a dot string to an ascii rendering of the diagram.

Needs a connection to the internet to work.

```pycon
>>> graph_dot = '''
...     graph {
...         rankdir=LR
...         0 -- {1 2}
...         1 -- {2}
...         2 -> {0 1 3}
...         3
...     }
... '''
>>>
>>> graph_ascii = dot_to_ascii(graph_dot)
>>>
>>> print(graph_ascii)

                 ┌─────────┐
                 ▼         │
     ┌───┐     ┌───┐     ┌───┐     ┌───┐
  ┌▶ │ 0 │ ─── │ 1 │ ─── │   │ ──▶ │ 3 │
  │  └───┘     └───┘     │   │     └───┘
  │    │                 │   │
  │    └──────────────── │ 2 │
  │                      │   │
  │                      │   │
  └───────────────────── │   │
                         └───┘
```

### lined.util.ensure_numerical_keys(k, names=None)

Returns a numerical version of the input key.
If `k` is None or an integer, will be returned as is.
If `k` is a string, it will return the (int) index of `k` in `names`.
If `k` is a slice, it will convert the k.start and k.stop to ints (or None).

```pycon
>>> ensure_numerical_keys(42)
42
>>> ensure_numerical_keys('bob', ['alice', 'bob', 'charlie'])
1
>>> ensure_numerical_keys(slice('bob', 'charlie'), ['alice', 'bob', 'charlie'])
slice(1, 2, None)
>>> ensure_numerical_keys(slice('bob'), ['alice', 'bob', 'charlie'])
slice(None, 1, None)
```

### lined.util.func_name(func)

The func._\_name_\_ of a callable func, or makes and returns one if that fails.
To make one, it calls unamed_func_name which produces incremental names to reduce the chances of clashing

### lined.util.incremental_str_maker(str_format='{:03.f}')

Make a function that will produce a (incrementally) new string at every call.

### lined.util.mro_items(type_obj)

Takes a type and returns an iterator over all class variables
throughout the type hierarchy (respecting the MRO).

```pycon
>>> sorted(set([k for k, v in mro_items(int) if not k.startswith('__')
...     and 'bytes' not in k and not callable(v)]))
['denominator', 'imag', 'numerator', 'real']
```

### lined.util.n_required_args(func)

Number of required arguments.

A required argument is one that doesn’t have a default, nor is VAR_POSITIONAL (\*args) or VAR_KEYWORD (\*\*kwargs).

#### NOTE
Sometimes a minimum number of arguments in VAR_POSITIONAL and VAR_KEYWORD are in fact required,
but we can’t see this from the signature, so we can’t tell you about that! You do the math.

```pycon
>>> n_required_args(lambda x, y, z=None, *args, **kwargs: ...)
2
```

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### lined.util.partial_plus(func, \*args, \*\*kwargs)

Like partial, but with the ability to add ‘normal function’ stuff
(name, doc) to the curried function.

#### NOTE
if no writable_function_dunders is specified will just act as the
builtin partial (which it calls first).

```pycon
>>> def foo(a, b): return a + b
>>> f = partial_plus(foo, b=2, __name__='bar', __doc__='foo, but with b=2')
>>> f.__name__
'bar'
>>> f.__doc__
'foo, but with b=2'
```

### lined.util.signature_from_first_and_last_func(first_func, last_func)

Returns a signature using the first_func for it’s params and last_func for
return annotations, both only if possible


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-29 19:23 UTC** from commit 30cbd9b on branch master, for **lined 0.1.25** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.25) is behind the latest release on PyPI (0.1.26): `pip install lined` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 30cbd9b9cea43910c8616749c0332afa82f6f199 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/lined          |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/lined                                                                  |
| Run          | 52595599653                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 30cbd9b9cea43910c8616749c0332afa82f6f199 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                             |
|---------------|-----------------------------|
| theme         | auto (Sphinx theme shibuya) |
| accent        | #834800                     |
| api_generator | autosummary                 |
| ignore        | tests/, scrap/, examples/   |
| agent_outputs | true                        |
| aggregates    | md                          |
| ai_artifacts  | true                        |

## Package on PyPI

Latest release: 0.1.26, newer than the documented version (0.1.25).

## Reproduce

```bash
git clone https://github.com/i2mint/lined && cd lined
git checkout 30cbd9b9cea43910c8616749c0332afa82f6f199
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


