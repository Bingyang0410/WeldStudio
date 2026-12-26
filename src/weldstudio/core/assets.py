"""Package-local names and URDF reference validation. No filesystem or network resolver."""
from xml.parsers import expat

from .models import PE_URDF_INVALID, WeldError

MAX_COMPONENT_BYTES = 192 * 1024**2
COMPONENT_FORMATS = (".hecz", ".hemz")


def _relative(path):
    # Inspect the original spelling before any path normalization. No URI decoding.
    if (not isinstance(path, str) or not path or any(ord(c) < 32 or c in '\\:%?#<>"|*' for c in path)
            or any(not s or s in (".", "..") or s.endswith((" ", "."))
                   for s in path.split("/"))):
        raise WeldError("ERR_ASSET_PATH", repr(path)[:256])


def asset_path(path):
    _relative(path)
    if not path.startswith("assets/"):
        raise WeldError("ERR_ASSET_PATH", path)
    return path


def require_asset(path, declared):
    if asset_path(path) not in declared:
        raise WeldError("ERR_MISSING_ASSET", path)


def validate_urdf(path, data, declared):
    """Stream XML events, rejecting declarations before any entity resolution."""
    parser = expat.ParserCreate(namespace_separator="}")
    root = None
    references = set()

    def reject(*args):
        raise WeldError(PE_URDF_INVALID, f"{path} · 禁止 DTD、实体声明及外部引用")

    def start(tag, attrs):
        nonlocal root
        local = tag.rsplit("}", 1)[-1]
        if root is None:
            root = local
            if root != "robot":
                raise WeldError(PE_URDF_INVALID, f"{path} · 根元素必须是 robot")
        if local == "include" or "http://www.w3.org/XML/1998/namespace}base" in attrs:
            reject()
        if local not in ("mesh", "texture"):
            return
        filename = attrs.get("filename")
        if not filename:
            raise WeldError(PE_URDF_INVALID, f"{path} · {local} 缺少 filename")
        _relative(filename)
        # Permit explicit ZIP-root asset names and standard URDF sibling references.
        resolved = filename if filename.startswith("assets/") else path.rpartition("/")[0]+"/"+filename
        require_asset(resolved, declared)
        references.add(resolved)

    parser.StartDoctypeDeclHandler = reject
    parser.EntityDeclHandler = reject
    parser.ExternalEntityRefHandler = reject
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    parser.StartElementHandler = start
    try:
        parser.Parse(data, True)
    except WeldError:
        raise
    except (expat.ExpatError, LookupError, ValueError) as exc:
        raise WeldError(PE_URDF_INVALID, f"{path} · {exc}") from exc
    return references
