# All 16 transfers

Each key identifies one folder of the data release. Width and height can change between revisions. The table gives the **new** shapes in YX order. The engineering split is for the geometry comparison. It is independent of the published validation mask.

| Case | Split | µm | t2 rows × columns | Validation file | Indexed chunks | Source supervision | Sampled | Beyond 16 px | Old render retained through¹ |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `0500p2-1` | development | 2.215 | 24,791 × 13,877 | yes | 3,083 | 45,291,573 | 99.81% | 7,093 | 2027-03-02 |
| `0841-1742` | test | 2.403 | 14,655 × 19,098 | yes | 1,312 | 19,440,069 | 99.53% | 11,302 | 2027-03-01 |
| `0841-w00` | development | 2.403 | 16,448 × 18,553 | yes | 1,619 | 24,334,267 | 98.78% | 94,227 | 2027-03-01 |
| `0841-1445` | test | 2.403 | 18,085 × 18,397 | yes | 1,040 | 14,940,957 | 99.78% | 261 | 2027-03-01 |
| `0139-w035` | development | 9.362 | 5,801 × 5,227 | absent | 124 | 1,071,121 | 99.34% | 0 | 2027-03-02 |
| `0139-w040` | test | 9.362 | 6,375 × 7,954 | absent | 190 | 1,629,734 | 99.26% | 0 | 2027-03-02 |
| `0139-w039` | test | 9.362 | 8,528 × 7,687 | absent | 68 | 576,220 | 98.46% | 1,056 | 2027-03-02 |
| `0139-w041` | test | 9.362 | 6,170 × 7,995 | absent | 55 | 555,629 | 99.28% | 0 | 2027-03-02 |
| `0139-w044` | test | 9.362 | 6,027 × 8,138 | absent | 111 | 1,190,307 | 99.51% | 0 | 2027-03-02 |
| `1667-w029` | development | 2.399 | 38,182 × 31,587 | yes | 1,830 | 25,442,627 | 99.11% | 62,381 | 2027-02-09 |
| `1667-w028` | test | 2.399 | 37,588 × 30,598 | yes | 1,435 | 19,895,207 | 99.47% | 20,812 | 2027-02-09 |
| `1667-w031` | test | 2.399 | 37,654 × 32,445 | yes | 3,736 | 51,502,655 | 98.90% | 203,530 | 2027-02-09 |
| `1667-w018` | test | 2.399 | 42,600 × 98,916 | yes | 17,389 | 252,744,550 | 98.96% | 911,038 | 2027-02-09 |
| `1667-w013` | test | 2.399 | 41,809 × 80,254 | absent | 3,708 | 53,581,425 | 98.96% | 191,649 | 2027-02-09 |
| `1667-w023` | test | 2.399 | 42,072 × 103,203 | yes | 6,605 | 95,646,759 | 99.20% | 262,602 | 2027-02-09 |
| `0009b-0557` | test | 2.401 | 25,333 × 20,511 | yes | 2,828 | 44,309,156 | 99.41% | 3,220 | 2027-03-02 |

¹ Minimum date recorded for the old render in the source catalogue. A mesh can have an earlier retention date. No deletion is assumed.

* **Sampled** counts distinct supervised source pixels reached at least once, divided by source supervision.
* **Beyond 16 px** counts original supervised pixels with no sampled supervised source location anywhere in the 33 × 33 square centred there. This shows where missed samples form larger gaps.
* **Indexed chunks** counts native 128 × 128 target chunks containing at least one supervised pixel. The 45,133 chunks cover 655,002,989 supervised target positions. Each is indexed once.
* **Validation file** records the presence of a separate source flag. The flag is never inferred for the six cases without one.

## Checks on delivered data

Each level of all 58 mask pyramids was reopened. Values, axis sizes, scales, support, counts and decimation were checked against full-resolution data. A second run of the export command produced the same raster files. Three paired CT requests per case checked real t2 chunk access. The [48 records](evidence/samples.json) give index, counts, shape and SHA-256 of the decoded CT bytes in C order. Selection used the first chunk, the chunk maximizing the smaller of supervised ink and supervised background counts (first in row order on ties), and the final chunk.

The 5,649,145 missed supervised locations include 1,134,378 ink positives. Of all misses, 3,715,897 lie beyond a one-pixel square radius, 3,292,733 beyond four and 1,769,171 beyond sixteen. The last group contains 327,165 supervised positives. Use the support mask, especially around excluded strips. Never interpret masked-out pixels as negatives.

Full [gap statistics](evidence/gaps.json), [source and target keys](evidence/counts.json), [per-scale counts](evidence/pyramids.json), [method](METHOD.md) and [attribution](DATA.md).
