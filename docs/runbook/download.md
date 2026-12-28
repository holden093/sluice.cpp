# Runbook: Download models

`sluice-download` downloads pinned model files and verifies their size and SHA-256 checksum. Each file goes into `<dir>/<model>/<filename>` and keeps the original publisher file name. The pinned catalog is in `catalog/models.catalog` and matches [Supported model files](../models/supported-files.md).

If `sluice-download` was built without `libcurl`, it supports `file:///` sources only. Install `libcurl` development files and configure with `-DSLUICE_DOWNLOAD_CURL=ON` to enable `http://` and `https://` downloads.

## List and inspect models

List every entry in the catalog:

```sh
build/sluice-download --list
```

Show the target path, size, SHA-256 checksum, profile, and paired n-gram table for one entry:

```sh
build/sluice-download --info qwen4-ud-iq4xs
```

## Download a model

Download Qwen4-35B-A3B Unsloth UD-IQ4_XS and its paired IQ4_NL n-gram table into `models/qwen4-35b-a3b/`:

```sh
build/sluice-download qwen4-ud-iq4xs
```

Download only the main model file and skip the paired table:

```sh
build/sluice-download --no-table qwen4-ud-iq4xs
```

Choose a different target folder:

```sh
build/sluice-download --dir /path/to/models qwen4-ud-iq4xs
```

## Use fallback sources

Pass `--source URI` more than once to try mirrors in order. You can also set `SLUICE_DOWNLOAD_SOURCES` to a space-separated or comma-separated list of source URIs. Any `--source` flag overrides `SLUICE_DOWNLOAD_SOURCES`.

```sh
build/sluice-download --source file:///mnt/mirror --source https://huggingface.co qwen4-ud-iq4xs
```

A `file:///` mirror can store files as `<root>/<model>/<filename>`, as `<root>/<filename>`, or in the Hugging Face path `<root>/<repo>/resolve/<revision>/<remote_path>`.

## Resume and verify

Every download writes to `<target>.part` first. If a partial file exists and is smaller than the expected size, the next run resumes from its current length. After the transfer finishes, `sluice-download` computes the SHA-256 checksum of `<target>.part` and moves it into place only after it matches. If a partial file is larger than expected or fails the checksum test, `sluice-download` deletes the partial file and exits with status 1.

Make sure that an existing download matches without transferring bytes:

```sh
build/sluice-download --verify-only qwen4-ud-iq4xs
```

If the target file already exists and matches both the expected byte count and SHA-256 checksum, `sluice-download` prints `already verified` and skips the download.
