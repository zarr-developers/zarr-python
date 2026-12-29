# Training on Patches of a Zarr Archive

This example trains a small forecast model on random patches of a Zarr archive, then
forecasts the whole grid and writes the result back as a new array. It solves the problem
that [xbatcher](https://xbatcher.readthedocs.io) and
[insitubatch](https://emfdavid.github.io/insitubatch/) address, with a model small enough to
need only NumPy.

The archive holds a temperature field and the wind that carries it along. The model sees a
patch of both at one time and forecasts the temperature one step later. It learns how the
wind moves the temperature, and beats the forecast that nothing changes.

The example shows how to:

- Declare a sample as `LazyArray` views of several arrays, selected by dimension name, where
  the arrays have different chunk grids and the target lies one step after the inputs
- Let patches wrap around the edges of the grid, with arrays of indices
- Split samples into training and validation sets by time, which reads nothing
- Shuffle runs of samples that share chunks, then shuffle the samples of each window, so that
  an epoch reads few chunks and a batch still mixes samples of several runs
- Plan each training sample once, and use the plan in every epoch
- Read a window of samples chunk by chunk into batch arrays, so that samples that need the
  same chunk share one read of it
- Read the next window in the background while training on the current one
- Forecast the whole grid in tiles, and write them back into a Zarr array

The script prints how many chunks an epoch needs, how many reads it would take to read every
sample alone, and how many chunks each epoch read. Larger windows and longer runs read fewer
chunks. Larger windows take more memory. Longer runs shuffle less, because the samples of a
run stay in the same window in every epoch.

## Running the Example

The script declares its dependencies inline
([PEP 723](https://peps.python.org/pep-0723/)), so the easiest way to run it is
with [uv](https://docs.astral.sh/uv/), which installs them automatically:

```bash
cd packages/zarr-indexing
uv run --with-editable . examples/training_on_patches/training_on_patches.py
```

Alternatively, run it with plain Python, in which case you must first install
`zarr`, `numpy`, and this checkout of `zarr-indexing` yourself:

```bash
cd packages/zarr-indexing
python examples/training_on_patches/training_on_patches.py
```
