# BloomFilter in Python

From the repository root, create the virtual environment and install all Python packages and
development dependencies with `uv`:

```bash
uv sync --all-packages --dev
```

Run the Bloom filter test suite from the repository root:

```bash
uv run pytest bloomFilter/python/tests
```

You can also build and test in a Docker container.

Build the container:

```bash
docker build -t bloom-filter-python-test .
```

Run the tests in the container:

```bash
docker run --rm bloom-filter-python-test
```
