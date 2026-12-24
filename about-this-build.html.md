# About this build

This documentation was built on **2026-12-24 03:41 UTC** from commit ae23aaa on branch master, for **lined 0.1.24** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | ae23aaac35cdbe6fbcb8577232c786e94e640f17 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/lined          |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/lined                                                                  |
| Run          | 51502346035                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | ae23aaac35cdbe6fbcb8577232c786e94e640f17 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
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

Latest release: 0.1.24, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/lined && cd lined
git checkout ae23aaac35cdbe6fbcb8577232c786e94e640f17
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
