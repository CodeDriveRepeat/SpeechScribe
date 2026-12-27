"""Small SDK doubles keep optional provider tests offline and deterministic."""

import sys
from types import ModuleType

import pytest


@pytest.fixture
def install_modules(monkeypatch):
    def install(definitions):
        modules = {}
        for name, attributes in definitions.items():
            parts = name.split(".")
            for index in range(1, len(parts) + 1):
                key = ".".join(parts[:index])
                if key not in modules:
                    module = ModuleType(key)
                    module.__path__ = []
                    modules[key] = module
                    monkeypatch.setitem(sys.modules, key, module)
                    if index > 1:
                        setattr(
                            modules[".".join(parts[: index - 1])],
                            parts[index - 1],
                            module,
                        )
            modules[name].__dict__.update(attributes)
        return modules

    return install
