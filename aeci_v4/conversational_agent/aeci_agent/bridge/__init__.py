"""Optional link to the older AECI project's intelligence (see bridge/aeci_bridge.py in the integration folder).

DISPLAY ONLY in this version: the older assessment is shown next to the agent's own; it does not choose the agent's
questions and does not change its classification. If the bridge is off, slow or down the agent behaves exactly as before.
"""
from .client import BridgeClient, BridgeError
from .link import BridgeLink, build_bridge_link

__all__ = ["BridgeClient", "BridgeError", "BridgeLink", "build_bridge_link"]
