"""`embedder` kinds, one module each; importing this package registers them all."""

from nuikit.registry import import_submodules

import_submodules(__name__)
