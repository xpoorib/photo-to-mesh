"""Launch the desktop UI, or the CLI when arguments are supplied."""
import sys

if len(sys.argv) > 1:
    from .cli import main
    raise SystemExit(main())

try:
    from .ui import main
except ImportError as exc:
    print(f"Desktop UI requires PySide6: {exc}. Install photo-to-mesh[gui], or use --help for the CLI.", file=sys.stderr)
    raise SystemExit(1)
raise SystemExit(main())
