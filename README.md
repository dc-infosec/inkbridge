# InkBridge · Ink masks for 16 t2 renders

**[Download the aligned masks and tile index](https://github.com/dc-infosec/inkbridge/releases/download/v1.0.0/inkbridge-t2-20261227.zip)** · [SHA-256](https://github.com/dc-infosec/inkbridge/releases/download/v1.0.0/SHA256SUMS) · [Case table](CASES.md) · [Method and evaluation](METHOD.md)

The Vesuvius Challenge's September 2026 ink labels still point at earlier registrations of sixteen surfaces. Open an old mask at the same coordinates on the replacement render and an annotation can land hundreds of pixels away. Resizing alone leaves a median displacement of 26.73 pixels in the held-out windows.

InkBridge supplies **sixteen converted datasets** for the exact replacement renders, including the three scrolls PHerc0139, PHerc0841 and PHerc1667 and fragments PHerc0500P2 and PHerc0009B. A local index lists **45,133 supervised t2 chunks**. Pick a chunk by ink coverage, then load its CT stack and aligned masks without fetching a whole scan or recreating the old geometry.

This is an independent research contribution. It follows [Villa issue 3159, item 1](https://github.com/ScrollPrize/villa/issues/3159) and the [registration discussion](https://github.com/ScrollPrize/villa/pull/3145). Villa already has a [general label-transfer implementation](https://github.com/ScrollPrize/villa/tree/c8f498097390750cf514c4029281f332ed863a15/vesuvius/src/vesuvius/tifxyz_label_transfer). The main contribution here is the complete converted data, with a conservative support mask, testable provenance and access by native t2 chunk.

![Five real PHerc1667 score maps comparing unchanged, resized and reprojected ink outlines. Teal blocks mark the gaps that must be ignored.](evidence/ink.png)

The orange line follows the annotation. In w018 it is displaced to the left at the original coordinates. In w013 the teal strip interrupts a stroke where geometric checks failed. Ignore those pixels. The background is an existing prediction with possible training overlap. A brighter pixel does not establish that ink is present.

## Read a sample

Use Python 3.12 from the repository root. Put the ZIP and checksum file from the [release](https://github.com/dc-infosec/inkbridge/releases/tag/v1.0.0) here. The data are for noncommercial research under [CC BY-NC 4.0](DATA.md).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
shasum -a 256 -c SHA256SUMS
python -m zipfile -e inkbridge-t2-20261227.zip .
```

This example uses one 448 KiB CT chunk and its small Zarr descriptor. The 124 entries for `0139-w035` can be browsed locally in `tiles.json`. Fetches require explicit opt-in. After the first read, use `download=False` for offline replay.

```python
from pathlib import Path
from inkbridge.assets import Cache, catalogue
from inkbridge.tiles import TileSet

key = "0139-w035"
folder = Path("inkbridge-t2") / key
tiles = TileSet(folder, catalogue()[key], Cache(Path("cache"), download=True))
sample = tiles[53]
usable = (sample["supervision"] > 0) & (sample["warp_support"] > 0)
ink = sample["inklabels"] > 0
print(tiles.rows[53])
print(sample["ct"].shape, usable.sum(), (ink & usable).sum())
```

The example prints the following two lines.

```text
[11, 16, 16384, 8911, None, None]
(28, 128, 128) 16384 8911
```

The patch starts at row 1,408 and column 2,048 of the **new** render. The target key is in `transfer.json`. If a run requires a validation split, respect the original split and any reserved regions before using a sample. A missing validation file leaves split membership unknown. Do not automatically assign those tiles to training.

### What is in a case?

| File | Meaning |
| --- | --- |
| `inklabels.zarr` | Original binary ink class transported to t2. Some positive pixels have no supervision. |
| `supervision.zarr` | Pixels carrying a supervised class, including supervised negatives. |
| `validation.zarr` | Original flag, present for 10 of 16 cases. Keep it separate. |
| `warp_support.zarr` | Accepted interpolation domain for this transfer. A zero excludes the pixel. |
| `transfer.json` | Source and destination keys, shapes, counts and distinct source hits. |
| `tiles.json` | Sorted rows of chunk coordinates, supervised counts, supervised positives and the same two counts restricted to the validation flag. Missing flags stay null. |

Each mask is a YX OME-Zarr 0.5 pyramid with six scales numbered 0–5. Level 0 uses the target canvas, `uint8`, values 0 and 255. Lower scales decimate from the top left. `TileSet` returns a ZYX CT block and YX masks at level 0. It trims edge chunks to the canvas. Chunk row and column are zero-based. Inspect `tiles.rows` before indexing because each uncached CT lookup is a remote read when enabled.

## What the transfer preserves

Of 652,152,256 supervised source pixels, **646,503,111 distinct positions (99.13%)** were sampled at least once. The new rasters contain 655,002,989 supervised positions, including 156,493,259 ink positives. Scale changes can duplicate a label or skip a pixel. A further 2,960,724 positive pixels outside supervision are preserved but excluded from these counts.

There are 5,649,145 unsampled supervised source pixels. **1,769,171 have no sampled supervised neighbour within a 16-pixel square radius** (a 33 × 33 square). Some gaps extend across strokes. [Case-specific counts](CASES.md) and the separate support channel expose that limitation. The public folders also lacked the prior mapping-validity channel described in eleven creation records. This release cannot distinguish prior seam fills from measured labels there.

## How close is the match?

The evaluation compared each estimate with an independent cross-correlation of local CT texture. All 144 planned windows on the twelve held-out render pairs passed the correlation and geometry checks. Four additional pairs were used in development. Distances below use full-resolution source pixels.

| Mapping | Median | 95th percentile | Maximum |
| --- | ---: | ---: | ---: |
| Same coordinates | 41.756 | 550.131 | 816.905 |
| Resize | 26.726 | 38.451 | 41.370 |
| Global affine fit | 2.163 | 5.994 | 7.416 |
| Local projection before rounding | 0.099 | 0.291 | 0.460 |
| Villa, sampled integer pixel | 0.406 | 0.787 | 1.103 |
| InkBridge, sampled integer pixel | 0.384 | 0.621 | 1.030 |

The last two rows compare the actual nearest-neighbour samples. The two implementations agree at 114 of 144 sites. InkBridge is closer at 25 and Villa at five. This is a small difference on a sparse sample. The figures do not establish general superiority, independent character recognition or newly legible text.

![Median distance by render pair for resize, affine and continuous local projection on a log scale](evidence/distance.png)

![CT texture in four test cases. Resize can select different fibres. Both geometric methods selected the same source pixel in these four examples.](evidence/windows.png)

[Window data](evidence/ct.json) · [Native Villa results](evidence/villa.json) · [Agreement with six score images](evidence/agreement.json) · [Full-resolution counts](evidence/counts.json) · [All pyramid counts](evidence/pyramids.json) · [Sample hashes](evidence/samples.json)

## Rebuild from source

```sh
python -m inkbridge list
python -m inkbridge export 0139-w035 out --cache cache --download
python -m inkbridge check 0139-w035 --cache cache --download
python -m comparison.gaps 0139-w035 out --cache cache
```

`export` creates a new case folder and refuses to replace an existing one. `check` uses twelve CT windows without creating a new export. Run either command again without `--download` to require cached inputs, using a fresh output parent for another export. All sixteen export inputs together occupy about 579 MB. The original CT check read another 787 MB of data over 1,445 requests. Whole-asset inputs are SHA-256 locked. CT range reads check bounds, response type and length, without a source digest. Use a trusted cache.

For other cases, replace the key in these examples. Older source assets can change or be retired after their retention periods. The mask archive can still be used with its named t2 renders even if a source asset disappears. [METHOD.md](METHOD.md) documents the optional Villa and ink-score checks, image selection and limitations.

```sh
python -m pip install -r requirements-test.txt
python -m pytest -q --cov=inkbridge --cov-branch --cov-fail-under=80
```

## Credit and disclosure

[Data, attribution and changes](DATA.md) · [MIT licence for original software](LICENSE) · [Vesuvius Challenge](https://scrollprize.org/)

OpenAI Codex carried out the research, implementation, experiments, figures and documentation under the account holder’s authorization. No independent human or papyrological review is claimed. This is an unofficial dataset for review by the community.
