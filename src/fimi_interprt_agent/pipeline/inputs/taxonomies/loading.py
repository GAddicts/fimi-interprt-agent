"""Read a taxonomy file."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.inputs.taxonomies.schema import Taxonomy


def load(path: Path) -> Taxonomy:
    """Return the taxonomy in the YAML file `path`."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return Taxonomy.model_validate(raw)
    except OSError as err:
        raise DataError(
            f"cannot read the taxonomy {path}: {err.strerror}; "
            "point `taxonomy` at an existing taxonomy file"
        ) from err
    except yaml.YAMLError as err:
        raise DataError(
            f"the taxonomy {path} is not valid YAML: {str(err).splitlines()[0]}; "
            "fix the file"
        ) from err
    except ValidationError as err:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in item['loc']) or 'file'}: {item['msg']}"
            for item in err.errors()
        )
        raise DataError(
            f"the taxonomy {path} is invalid: {problems}; "
            "fix the file to match the taxonomy format"
        ) from err
