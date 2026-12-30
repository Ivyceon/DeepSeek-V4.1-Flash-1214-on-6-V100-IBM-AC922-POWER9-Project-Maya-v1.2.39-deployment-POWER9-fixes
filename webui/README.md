# `webui/` — already-patched files of the ported Strata WebUI

These are **complete, ready-to-use copies** of the two files changed by
`patches/0003-webui-nvlink-monitor-card.patch`:

| File (drop into `maya-webui/`) | Bytes | SHA-256 |
|---|---:|---|
| `serve/telemetry.py` | 120,737 | `cba3744de4fcff4acbc635ce465ba7326ec2fa87e771155996d74ac44e4897ae` |
| `serve/web/app.js` | 118,840 | `7a868f0ab9f73842813548a3f9f916e41c4eed38a62b4dfa41ca478dfbddabd7` |

They are the exact files running in production (`maya-webui/`, LF line endings).
The rest of the WebUI is the unmodified **strata-official `terminal/` tree**
(≈41 MB, 350+ files), which is not vendored here:

1. Get `terminal/` from <https://github.com/Niko1221/Strata> (the snapshot this
   work is based on is the v1.1.17-era tree; baseline CRLF SHA-256 values are in
   [`../patches/README.md`](../patches/README.md)) and copy it as `maya-webui/`.
2. Apply `patches/0003-webui-nvlink-monitor-card.patch` with `patch -p1` if your
   two baseline files match those hashes.
3. If upstream has moved and the patch does not apply, overwrite
   `maya-webui/serve/telemetry.py` and `maya-webui/serve/web/app.js` with the two
   files from this directory.

No `serve.server` change, no Maya engine change; to revert, restore the two
original upstream files.
