# How InkBridge moves a label

A t2 pixel and its counterpart on an older surface render refer to the same physical material in one scan. Their image coordinates can differ by hundreds of pixels. The scan-space coordinates provide a common frame. The method deliberately handles just the 16 specified revisions, each with the source and target in the **same scan**. It assumes the two canvases have similar orientation and scale. It cannot register arbitrary scans, recover geometry that was never acquired, or reverse a publication error in the initial annotation.

## Identify the inputs

The problem and prior measurements come from [daskaersan’s data note](https://github.com/ScrollPrize/villa/issues/3159) and the [Villa registration discussion](https://github.com/ScrollPrize/villa/pull/3145) involving milkem223 and nerln. [Villa’s label-transfer tool](https://github.com/ScrollPrize/villa/tree/c8f498097390750cf514c4029281f332ed863a15/vesuvius/src/vesuvius/tifxyz_label_transfer) already supports transferring between surfaces, including more general cases.

For each 20260918 ink-label package, follow its recorded target render. Select its published replacement at `properties.superseded_by.path`. Resolve the two meshes through the derivation records of both renders. Require the same scan and segment, the expected revision, and native level-0 shapes. An annotation-canvas correction recorded in the creation history of the already transferred labels must not be applied again.

[The fixed case list](inkbridge/cases.json) records source keys, label counts, the engineering split and the published retention date of each older render (`expires`). The date gives a minimum retention commitment. It is not a confirmed date of deletion. Older meshes have separate retention dates. [Asset enumeration](inkbridge/assets.py) specifies the sequence corresponding to the `files` entries, each a pair of byte size and SHA-256 digest. There are 286 locked objects, 579,040,750 bytes in total. A new version of a single locked object causes verification to stop.

The 16 [public label prefixes](evidence/source-folders.json) contained 546 objects in total. Each array had a group description plus array metadata and one shard at each of six scales. The exporter needs only the group description and level 0. The earlier `mapping_validity` layer mentioned in eleven creation records was absent in these public folders. InkBridge makes no assumptions about its values.

## From target pixel to source pixel

1. Work in row–column order on both canvases, and XYZ in the common scan. Load the three TIFXYZ coordinate grids and reverse the metadata scale from XY into YX order. The [renderer source](https://github.com/ScrollPrize/villa/tree/c8f498097390750cf514c4029281f332ed863a15/volume-cartographer) informs the centre convention. On each axis, a canvas coordinate `p` corresponds to grid coordinate `grid_count / 2 + (p - (canvas_count - 1) / 2) * scale`. Interpolate complete quadrilateral cells bilinearly and compute both tangents. Reject missing corners, degeneracy and out-of-domain values.
2. Place target knots at `−16 + 32 n` along each axis. For a target point `u`, seed the old canvas at `(u + 0.5) * old_shape / new_shape - 0.5`. Project the target's XYZ onto the old surface with four local Gauss–Newton updates. Each update solves the two-tangent least-squares problem, with a per-axis limit of 48 pixels. Avoid global nearest-sheet searches.
3. Reject a knot when the distance between surface samples exceeds 16 scan voxels at high resolution or 5 at 9.362 µm. Also require normal cosine at least 0.90, displacement from the resize seed at most 96 pixels, and a round trip within 2 target pixels after two reverse updates. These are conservative engineering limits for these scans. Nearby folds can still cause errors.
4. Store the offset to the old canvas. Use a bilinear cell only if all four knots are accepted and the offset change on each edge is at most 0.35 times the knot pitch. The Frobenius norm of the offset derivative inside such a cell stays below 0.5. This prevents a local fold of the interpolation and gives no global sheet-identity guarantee.
5. Sample source channels jointly at `floor(position + 0.5)`. Write zero outside geometric support and provide the support as a separate channel. Never blend category values or extend across rejected cells. Create six OME-Zarr 0.5 levels with repeated `[::2, ::2]` decimation, YX dimensions and physical scales in micrometres. The output is sharded Zarr v3, with zero fill. The sparse representation avoids storing the empty canvas in full.
6. Count each distinct supervised source location reached at least once in a bit set. An expanded raster can have more supervised output pixels than the original without adding information. Separately index every target 128 × 128 chunk with supervision. The [loader](inkbridge/tiles.py) reads one matching native t2 CT chunk per sample and checks mask counts on access.

See [geometry](inkbridge/geometry.py), [field interpolation](inkbridge/warp.py) and [export](inkbridge/export.py).

## Independent CT check

Four cases informed development — `0500p2-1`, `0841-w00`, `0139-w035` and `1667-w029`. The other twelve render pairs were held back for the primary comparison. The split is by render pair. Some pairs share a papyrus. These labels have their own validation flags, independent of this engineering split.

Before correlating the twelve test pairs, fix twelve sites per pair. Take 128-pixel tile centres away from the edges whose centre-based resize lands on old supervision sampled at stride 16. Start at the candidate nearest the candidate centroid and repeatedly choose the candidate farthest from the selected set. Selection reads neither mesh values nor CT intensities. These sites emphasize supervised areas. They cannot establish alignment everywhere, particularly at holes and borders.

For each site, compare the 7 × 31 × 31 t2 intensity patch with the old scan render centred at the rounded resize estimate. Subtract a spatial Gaussian blur of sigma 2 independently on each layer. Evaluate normalized 3D cross-correlation over ±64 columns, ±64 rows and up to ±15 layers (±10 on the 28-layer scans). Refine each axis using a three-sample parabolic peak. Require an interior maximum of at least 0.55 with a margin of 0.07 over candidates outside the four-voxel Chebyshev neighbourhood. Keep rejected windows in the records. No mesh estimate enters this search.

Distances are Euclidean in **source canvas pixels** in the two horizontal axes. The auxiliary depth shift only supports matching. Different samplings of the same raw scan can have correlated artefacts. The measured peak is a reference estimate with finite precision. It provides no letter-level ground truth.

| Baseline | Definition |
| --- | --- |
| Same | Use the target coordinates on the source canvas |
| Resize | Centre-preserving scale by the canvas dimensions |
| Affine | Least-squares fit to a regular subsample of the same accepted geometry knots, normally 128 pixels apart |
| InkBridge continuous | Interpolated map before raster rounding |
| InkBridge nearest | Actual integer source coordinate used for training masks |
| Villa nearest | Integer source index from the native triangle-based rasterizer with its default distance rule |

The Villa comparison was added after the primary evaluation on the same fixed sites. It uses its own prepared native sampler with the full source and target grids, identity scan transform, explicit native output shape, eight nearest vertices, the default automatic distance threshold and seam filling off. No point rejected by one method is silently replaced. The script rasterizes the 12 one-pixel windows per case after preparing the complete map. It measures point agreement only. No claims are made about speed or relative coverage of the two full rasterizers.

[The CT panel](evidence/windows.png) shows the first planned window from the first test pair of each represented papyrus or fragment in catalogue order. Each 31 × 31 image averages seven layers. Old-render crops use the same rounded CT depth correction. The panels in each row share one intensity scale. The right two images are identical at these four sites. The [full records](evidence/ct.json) and [Villa comparison](evidence/villa.json) also include sites that differ.

## Independent accounting of gaps

Run `python -m comparison.gaps 0139-w035 out --cache cache` after an export. This reconstructs which source pixels the delivered supervised output reached and compares them to the original supervision raster. It counts missed locations with no hit inside a square of radius 1, 4 or 16 old pixels. An isolated miss among retained pixels can be due to resampling. Larger holes can occur near steep changes, masks and scan boundaries. Proximity alone cannot establish a unique cause.

## Secondary check against published scores

[Six t2 predictions](inkbridge/predictions.json) for PHerc1667 use the same model identifier `20260417190342`. Use each full-resolution score image and the new mask at level 4. For every supervised element of this 16-pixel subgrid, fix its sampled old label and compare the score at the target location implied by each mapping. All methods use the same included samples. Discard any sample outside a compared canvas. Count wins over positive-negative pairs with half credit for tied scores, then report an unweighted mean over the six segments.

On 1,960,470 positions (470,605 positive), all were in bounds. The mean AUC was 0.76805 at unchanged coordinates, 0.90739 after resize, 0.91569 with the global affine model and 0.91585 with local projection. The last difference is small. The score model may have seen these labels during training. Agreement does not demonstrate improved ink detection. [Per-segment numbers](evidence/agreement.json) include each image digest.

The [prediction panel](evidence/ink.png) includes every test segment with a matching score image. For display, search 1,536-pixel squares on a 128-pixel grid. At stride 16 require at least 66% supervision with 5–95% ink among supervised positions. Use the qualifying centre closest to the centroid of all supervised sites. Neither the prediction values nor the comparison errors select the crop. [Coordinates](evidence/ink-crops.json) are top-left YX. Orange contours follow the binary labels. Teal marks unsupported regions in the last column. Disagreements remain visible, especially in w031 and w023.

To repeat the score comparison after exporting a case, obtain the exact TIFF listed for it in `inkbridge/predictions.json` from the [public bucket](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/). Pass the local path explicitly. The six images total 1,360,157,304 bytes compressed and the largest exceeds four billion pixels. The score command reads one complete TIFF page at a time. Allow several GiB of RAM.

```sh
python -m inkbridge score 1667-w029 out --cache cache --prediction /path/to/the/published.tif
```

## Repeating the optional Villa comparison

Use the [specified revision of Villa](https://github.com/ScrollPrize/villa/tree/c8f498097390750cf514c4029281f332ed863a15) in a separate environment with [vc_reader](https://github.com/ScrollPrize/villa/tree/c8f498097390750cf514c4029281f332ed863a15/vc_reader) built and the InkBridge requirements installed. The following assumes an already populated case cache. Only the transfer subpackage needs to be on the Python search path. No patch to Villa is required.

```sh
export PYTHONPATH="/path/to/villa/vesuvius/src/vesuvius${PYTHONPATH:+:$PYTHONPATH}"
python -m comparison.villa 0139-w035 --cache cache
```

The reference used CPython 3.12 on Linux ARM64, the CPU reader, vc-delta3d v0.3.2 and six mapper workers. The [comparison script](comparison/villa.py) reads the stored CT reference for each window. To remeasure that reference too, use `python -m inkbridge check` per case as shown in the [quick start](README.md).

Data credit and redistribution conditions are in [DATA.md](DATA.md).
