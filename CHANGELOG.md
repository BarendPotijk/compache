# Changelog

What changed for people who use compache. Releases up to 0.15.4 are described by their [tags](https://github.com/BarendPotijk/compache/tags).

## Unreleased

### Added

- `stats["errors"]`, exported by the proxy as `compache_errors_total`: the times compache failed and left a request, or the rest of a conversation, without the policy. Each is logged with its traceback. A request that could not be read used to pass without a word, on the same counter as requests left alone by design.
- `COMPACHE_STRICT`: set it to `1` in tests and staging to have such an error raised where it happens before a request goes out.
- Type annotations on `fit`, `replay`, `profile`, `model_spec`, `default_policy`, `tool_group`, `wrap`, the HTTP client factories, `thread`, `Policy.load`, `save` and `session`, and `Live`.

### Changed

- A keep-warm ping is decided by the time at which it goes out. Pings go out one after another, and one that waited for the others until its cache had expired is no longer sent.
- `compache.__version__` is read from the installed package. A source tree that was never installed reports `0+unknown`.
- A wire dialect's `scan` raises `wire.LeftAlone`, not `ValueError`, for a conversation that the provider keeps.

### Fixed

- `fit`, `replay` and `profile` on no threads raise `ContractError`. `compache fit` on an empty file printed a traceback.
- On a chat policy, `Session.follows`, `thought`, `carries` and `without` raised `AttributeError`. They leave the session as it is. `Session.elsewhere` raises `ContractError` there, and without a prepared turn.
- A stream that broke off behind the proxy was answered a second time, with a 502 written into the open response. The connection is closed instead.
