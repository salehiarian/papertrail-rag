"""Environment and dependency health checks."""
from __future__ import annotations

import subprocess
import sys
from typing import Tuple


_SUPPORTED_PYTHON_MIN = (3, 10)
_SUPPORTED_PYTHON_MAX_EXCLUSIVE = (3, 14)


def check_python_version() -> Tuple[bool, str]:
    """Check if Python version is supported.
    
    Returns (is_ok, message).
    """
    vi = sys.version_info
    ok = (
        (vi.major, vi.minor) >= _SUPPORTED_PYTHON_MIN
        and (vi.major, vi.minor) < _SUPPORTED_PYTHON_MAX_EXCLUSIVE
    )
    if ok:
        return True, f"Python ok: {vi.major}.{vi.minor}.{vi.micro}"
    return (
        False,
        f"Unsupported Python: {vi.major}.{vi.minor}.{vi.micro} (supported: 3.10–3.13)",
    )


def check_pip() -> Tuple[bool, str]:
    """Run pip check to verify no broken dependencies.
    
    Returns (is_ok, message).
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "check"],
            capture_output=True,
            text=True,
        )
    except Exception as e:
        return False, f"Failed to run pip check: {e}"

    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    details = "\n".join([s for s in [out, err] if s])

    if proc.returncode == 0:
        return True, (details or "No broken requirements found.")
    return False, (details or "pip check reported problems")


def check_numpy_typing() -> Tuple[bool, str]:
    """Check NumPy typing imports (catches corrupted NumPy installs).
    
    Returns (is_ok, message).
    """
    try:
        import numpy as np

        from numpy._typing import NDArray

        return True, f"NumPy ok: {np.__version__}"
    except Exception as e:
        return False, f"NumPy typing import failed: {e}"


def run_all_checks() -> int:
    """Run all health checks and print results.
    
    Returns process exit code (0 ok, 1 unhealthy).
    """
    print("lit-assistant doctor")
    print(f"Python executable: {sys.executable}")

    ok = True

    py_ok, py_msg = check_python_version()
    print(("OK" if py_ok else "FAIL"), "-", py_msg)
    if not py_ok:
        ok = False
        print("Fix: install Python 3.12 and recreate the venv:")
        print("  python3.12 -m venv .venv")
        print("  source .venv/bin/activate")
        print("  python -m pip install -U pip")
        print("  python -m pip install -e '.[dev]'")

    pip_ok, pip_msg = check_pip()
    print(("OK" if pip_ok else "FAIL"), "- pip check")
    if pip_msg:
        print(pip_msg)
    if not pip_ok:
        ok = False
        print("Fix: repair your environment (typical):")
        print("  python -m pip install -U pip")
        print("  python -m pip install -e '.[dev]'")

    np_ok, np_msg = check_numpy_typing()
    print(("OK" if np_ok else "FAIL"), "-", np_msg)
    if not np_ok:
        ok = False
        print("Fix: force-reinstall NumPy (handles corrupted installs):")
        print("  python -m pip install --force-reinstall --no-cache-dir 'numpy<2'")

    if ok:
        print("All checks passed.")
        return 0

    print("One or more checks failed.")
    return 1
