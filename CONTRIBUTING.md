# Contributing

## Set up

```sh
python -m pip install -e . --group dev     # pip 25.1 or later. Or: uv sync
```

compache has no runtime dependencies. The `dev` group in `pyproject.toml` holds what the checks run with.

## Before you push

```sh
ruff check . && ruff format --check .
mypy
python -m pytest -q                        # about five minutes
node --test site/*.test.mjs                # the calculator
```

CI runs the same four, and on one Python version measures what the tests reach: `coverage report` fails under the floor in `pyproject.toml`. To see the report yourself, run `coverage run -m pytest -q` and then `coverage report`. The tests for the SDK adapters skip unless the SDKs are installed. CI's `sdks` job installs their latest, and the workflow runs weekly as well, because those packages change without a commit here.

## What the code keeps to

1. **It fails open, and says so.** On the request path an error never reaches the application: the request goes out as the application wrote it. It is never silent either. Every `except Exception` logs with its traceback or raises, or carries a `# noqa: BLE001` and a line that says why it does neither, which ruff checks. An error that lets a request go out unchanged, or makes the policy stand down from a conversation, is counted in `stats["errors"]`. The tests run with `COMPACHE_STRICT=1`, which raises such an error where it happens before the request goes out.
2. **No runtime dependencies.** SDKs and frameworks are the application's to install. Import them inside the function that needs them.
3. **Types ratchet one way.** mypy does not check every module yet, and in those it checks, only the bodies of functions that are annotated. `pyproject.toml` lists the modules it skips. A module leaves that list when it is clean, and none joins it. New public functions are annotated.
4. **Every API has the same names.** The four wire dialects implement one set of methods, and `DialectTests` holds them to it. A new method goes into all four, or into that test's list of what only some have.
5. **Tests go through the entry points an application uses:** `Live.exchange`, `compache.wrap`, the proxy, the command line. A test is named for what it shows, as a sentence.
6. **New names are the provider's.** In identifiers and comments, prefer the terms a reader can search for: cache breakpoint, tool result, turn.

## Releasing

The package takes its version from `pyproject.toml`. `integrations/hermes/plugin.yaml` names it too, and a test holds the two together. `docs/README.md` names the latest release. Move the entries under "Unreleased" in `CHANGELOG.md` to the new version, bump the version in those places, tag `vX.Y.Z` and push the tag. The release workflow checks the tag against the version, runs the tests, builds, and publishes to PyPI.
