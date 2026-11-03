"""Loads the registered reset-memory function from scripts/ without changing sys.path order."""
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "a1_reset_memory_registered", os.path.join(os.environ["SUPERDEX_ROOT"], "scripts", "a1_reset_memory.py")
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
apply_velocity_reset_memory = _mod.apply_velocity_reset_memory
