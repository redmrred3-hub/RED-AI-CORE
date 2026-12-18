"""Runtime diagnostics CLI entry point delegating to core.diagnostics."""
from core.diagnostics import run_system_diagnostics


def run_diagnostics():
    return run_system_diagnostics()


if __name__ == "__main__":
    for key, value in run_diagnostics().items():
        print(f"{key}: {value}")
