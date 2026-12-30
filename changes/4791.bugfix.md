`ObjectStore.get_partial_values` now returns `None` for a key that does not exist, as the `Store` contract says, instead of raising `FileNotFoundError` and losing the results for the other keys.
