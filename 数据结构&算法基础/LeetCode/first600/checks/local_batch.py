"""Shared judge type bindings for independent checks."""
class Batch:
    def __init__(self, scope, env=None):
        self.scope=scope
        self.env=env or {}
