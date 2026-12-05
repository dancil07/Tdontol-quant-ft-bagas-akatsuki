"""Print what the installed compressed-tensors offers around the pack-quantized reader (facts for ct_reader_check.py)."""
import importlib
import inspect
import pkgutil

import compressed_tensors as ct
import compressed_tensors.compressors as comp

print("compressed_tensors", ct.__version__)
for m in pkgutil.walk_packages(comp.__path__, "compressed_tensors.compressors."):
    print("module", m.name)


def first_doc(obj):
    d = inspect.getdoc(obj)
    return d.splitlines()[0] if d else "(no doc)"


def show(label, obj):
    try:
        print(f"{label}{inspect.signature(obj)} :: {first_doc(obj)}")
    except Exception as e:
        print(f"{label} <{e!r}>")


cls = None
for m in pkgutil.walk_packages(comp.__path__, "compressed_tensors.compressors."):
    try:
        mod = importlib.import_module(m.name)
    except Exception as e:
        print("import failed", m.name, repr(e))
        continue
    if hasattr(mod, "PackedQuantizationCompressor") and cls is None:
        cls = mod.PackedQuantizationCompressor
        print("PackedQuantizationCompressor defined/seen in", m.name, "module attr:", cls.__module__)
    for fn in ("unpack_from_int32", "pack_to_int32"):
        if hasattr(mod, fn) and getattr(getattr(mod, fn), "__module__", "") == m.name:
            show(f"{m.name}.{fn}", getattr(mod, fn))
if cls is not None:
    print("MRO", [c.__name__ for c in cls.__mro__])
    for n in sorted(dir(cls)):
        if n.startswith("_") and n not in ("__init__",):
            continue
        a = getattr(cls, n)
        if callable(a):
            show(f"PackedQuantizationCompressor.{n}", a)
    for n in ("format", "compression_param_names"):
        print(n, getattr(cls, n, "(absent)"))

# sources of the reader functions (to explain a difference between our packing and the library's)
import compressed_tensors.compressors.pack_quantized.helpers as h
print("==== helpers source ====")
print(inspect.getsource(h))
print("==== decompress source ====")
print(inspect.getsource(cls.decompress))
