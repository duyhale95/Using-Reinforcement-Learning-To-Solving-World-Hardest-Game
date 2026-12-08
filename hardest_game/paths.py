"""Paths for a Git checkout and its experiment artifacts."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS = PROJECT_ROOT / "assets"
ARTIFACTS = PROJECT_ROOT / "artifacts"
LOCAL_RUNS = ARTIFACTS / "local"


def project_path(path):
    """Resolve a user-supplied relative path against the repository root."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@contextmanager
def atomic_output(path):
    """Replace a file only after its new contents have been written and closed."""
    path = project_path(path)
    file = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    temporary = Path(file.name)
    try:
        with file:
            yield file
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
