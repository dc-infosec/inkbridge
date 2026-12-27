# Data origin and use

The original InkBridge software and documentation are released under the [MIT licence](LICENSE). This excludes the underlying scan data, annotations and their derivatives.

The data used here come from the [Vesuvius Challenge open data collection](https://scrollprize.org/data#licenses), © Vesuvius Challenge and its contributors. The remapped masks, tile indices, data-derived manifests, figures and associated measurements are shared under [Creative Commons Attribution–NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/). Keep attribution and licence information with copies, state further changes, and use these materials for noncommercial purposes. No endorsement by Vesuvius Challenge or a data contributor is implied.

## Dataset citation

*Vesuvius Challenge – CT Scans of Herculaneum Papyri*. Vesuvius Challenge. [Data and citation instructions](https://scrollprize.org/data#how-to-cite).

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales.

These transfers use the 2025–2026 scans identified in the case catalogue. PHerc1667 is represented here by volume `20251217075048`. The files used are listed under the current public collection.

## Inputs and changes

The [catalogue](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json) snapshot inspected for this release had SHA-256 `fd5fbd617deed44d90fd9c48b30e5ff6f3a5b28ed29e1fa02d20ecb1c124c676` for the compressed object. The live catalogue changes. Each case's `transfer.json` names the exact source labels and both renders within `s3://vesuvius-challenge-open-data/`. The code distribution contains the mesh and object locks in `inkbridge/cases.json`. To locate a public file, prepend the bucket URL `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/` to its key.

InkBridge (dc-infosec, December 2026) reprojects already published 20260918 categorical masks onto the corresponding revision-2 surface renders of the same scans. It adds a geometric support layer, six decimated scales including level zero, and an index by target chunk. Labels outside support are zeroed. The method creates no hand annotations. It leaves the original files unchanged. The comparison figures in the code repository show computed measurements, CT intensity crops averaged over layers, or existing predictions with mask contours. The release archive contains no raw CT volumes, meshes, model weights or prediction TIFFs.

The derivative fields inherit source limitations. For eleven inputs, source metadata describes an earlier mapping-validity channel which the public label folders did not contain when checked. The separate `warp_support` layer describes only this transfer. Do not treat it as evidence that a prior seam fill was measured. The five PHerc0139 inputs were annotated on their older native renders. Validation flags are carried separately wherever they exist. Each research protocol remains responsible for its own splits and data exclusions, including any reserved competition regions. Do not use all tiles as training data by default.
