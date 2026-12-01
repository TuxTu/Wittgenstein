"""Every error witt raises for a request it cannot honour: catch ``WittError``
for all of them. Each is also the built-in error its kind of problem has
always been (a bad address or value is a ValueError)."""


class WittError(Exception):
    """Base of witt's errors."""


class SiteError(WittError, ValueError, KeyError):
    """An address names a site that does not exist on this model. Also a
    KeyError, as a missing key of the model's sites."""

    def __str__(self) -> str:                     # KeyError would quote the message
        return str(self.args[0]) if self.args else ""


class EditError(WittError, ValueError, RuntimeError):
    """An in-place operation torch refuses for these shapes or dtypes (a value
    that does not broadcast, a dtype that cannot be held), refused at the line
    that writes it. A RuntimeError, as torch raises it, and a ValueError, as
    witt's other bad values are."""


class CompileError(WittError, ValueError):
    """The edits cannot be executed as written."""


class WireError(WittError, ValueError):
    """A program that a backend must refuse."""


class BackendError(WittError, RuntimeError):
    """The backend could not execute a request as specified."""
