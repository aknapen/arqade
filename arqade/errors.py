'''
    Base class for Arqade's user-facing errors.

    These report a problem with what was asked for or with data on disk -- an
    unsupported code instance, a predecoder that has not been built, a pipeline
    whose structure cannot be interpreted -- rather than a bug in Arqade. Every
    entry point catches `ArqadeError` and prints it without a traceback, so
    anything raised for the user's benefit should derive from it.

    This module deliberately imports nothing, so both `arqade.arqade_builder` and
    `arqade.codes.registry` can depend on it without depending on each other.
'''

__all__ = ["ArqadeError"]


class ArqadeError(Exception):
    '''An actionable problem with a request or with predecoder data on disk.'''
