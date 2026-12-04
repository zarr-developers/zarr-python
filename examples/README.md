# Zarr Python Examples

This directory contains complete, runnable examples demonstrating various features and use cases of Zarr Python.

## Directory Structure

Each example is organized in its own subdirectory with the following structure:

```
examples/
├── example_name/
│   ├── README.md          # Documentation for the example
│   └── example_name.py    # Python source code
└── ...
```

## Adding New Examples

To add a new example:

1. Create a new subdirectory: `examples/my_example/`
2. Add your Python code: `examples/my_example/my_example.py`. Start it with a [PEP 723](https://peps.python.org/pep-0723/) header that lists its dependencies, including `zarr`. `just test-examples` runs every example against your local checkout, and CI runs it on every pull request.
3. Create documentation: `examples/my_example/README.md`
4. Create a documentation page at `docs/user-guide/examples/my_example.md`. The documentation page should simply link to the `README.md` and the source code, e.g.:

    ````
    # docs/user-guide/examples/my_example.md
    --8<-- "examples/my_example/README.md"

    ## Source Code

    ```python
    --8<-- "examples/my_example/my_example.py"
    ```
    ````
5. Update `mkdocs.yml` to include the new example in the navigation.

### Example README.md Format

Your README.md should include:

- A title (`# Example Name`)
- Description of what the example demonstrates
- Instructions for running the example

## Reproducers

`metadata_compatibility/` is a different kind of example. It does not teach a feature; it reproduces the entries of the [Metadata compatibility](https://zarr.readthedocs.io/en/latest/metadata-compatibility/) page. Each function in the script stores arrays or groups with one kind of non-conformant or unregistered metadata, and asserts that `zarr` reads or writes them as the page says. It has no page under `docs/user-guide/examples/`: the Metadata compatibility page shows each function under the entry it reproduces. The scripts in `metadata_compatibility/releases/` run with old releases of `zarr`, so they sit one directory down, where `tests/test_examples.py` does not collect them.
