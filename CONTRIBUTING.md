# Contributing

The most useful report is a small `.cu` file that translates wrongly, with what you expected.

```bash
python3 -m unittest discover tests         # translates, builds and runs everything on your GPU
python3 scripts/reference.py               # after changing a header or a message
python3 scripts/hecbench.py HeCBench/src --work /tmp/hec --json hec.json   # coverage, see docs/hecbench.md
```

- A new device function goes in `runtime/cuda2metal_device.h` (the Metal side) and `parse/c2m_device_api.h` (so clang knows it), with a check against a CPU version in `tests/programs`.
- A new message goes in `diagnostics.py` with a sample in `tests/test_cuda2metal.py`. A test fails if a message has no sample.
- If something has no faithful equivalent in Metal, report it. Do not translate it into something close.
- Test programs must also be valid CUDA, so they can be checked on an NVIDIA GPU.
