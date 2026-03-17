from __future__ import annotations

import sys
from pathlib import Path


def load_pylibfranka():
    try:
        import pylibfranka as franka

        return franka
    except ImportError:
        workspace_root = Path(__file__).resolve().parents[2]
        candidate = workspace_root / "libfranka-0.20.5"
        if candidate.exists():
            sys.path.insert(0, str(candidate))
        try:
            import pylibfranka as franka

            return franka
        except ImportError as exc:
            raise ImportError(
                "Failed to import 'pylibfranka'. Install it with "
                "`pip install pylibfranka` or `pip install ./libfranka-0.20.5`."
            ) from exc

