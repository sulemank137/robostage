"""Local socket between the kitchen sim (py3.11) and the Alpamayo server (py3.12)."""
import os

ADDRESS = ("127.0.0.1", int(os.environ.get("ALPAMAYO_PORT", 6010)))
AUTHKEY = b"g1-kitchen"
