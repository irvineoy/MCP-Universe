"""
Helper functions and classes for component management and documentation inheritance.

This module provides utility classes for automatic docstring inheritance.
"""
# pylint: disable=too-few-public-methods
from abc import ABCMeta


class AutodocABCMeta(ABCMeta):
    """
    Metaclass for inheriting docstrings in abstract base classes.

    This metaclass ensures that inherited methods of an abstract base class
    also inherit the docstrings from their parent classes.
    """

    def __new__(mcs, classname, bases, cls_dict):
        cls = super().__new__(mcs, classname, bases, cls_dict)
        for name, member in cls_dict.items():
            if member.__doc__ is None:
                for base in bases[::-1]:
                    attr = getattr(base, name, None)
                    if attr is not None:
                        member.__doc__ = attr.__doc__
                        break
        return cls
