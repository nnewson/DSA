# RedBlackTree in Python

From the repository root, create the virtual environment and install all Python packages and
development dependencies with `uv`:

```bash
uv sync --all-packages --dev
```

Run the red-black tree test suite from the repository root:

```bash
uv run pytest redBlackTree/python/tests
```

You can also build and test in a Docker container.

Build the container:

```bash
docker build -t red-black-tree-python-test .
```

Run the tests in the container:

```bash
docker run --rm red-black-tree-python-test
```
