# Tests

Run the tests from the repository root. The Python suite uses `unittest` and
the Audacity 4 effect tests use Node's built-in test runner:

```bash
python3 -m unittest discover -s tests -t . -p 'test_*.py'
node --test tests/test_eta.js tests/test_precision.js tests/test_resume.js
```

On Windows, use the Python environment configured for the bridge in place of
`python3`. The native ABI test requires a compiled library and runs separately:

```bash
python3 tests/test_native.py audacity4-native/build/linux/x86_64/openvino_bridge_native.so
```

Isolated GPU and audio trial launchers are kept under the ignored `local/trials/`
directory on the development workstation. They need saved local fixtures and
model weights and are not part of the portable test suite.
