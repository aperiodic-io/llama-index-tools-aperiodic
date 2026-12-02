"""The error the tools turn into a message for the model."""


class AperiodicToolError(Exception):
    """A refusal or failure worded so a model can correct its next call."""
