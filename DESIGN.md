# LaoAgri — Dark Geo Intelligence

## Source and scope
The supplied Stitch desktop and mobile exports cover Overview only. This implementation adapts that visual language to all five existing pages. It is a native Streamlit adaptation, not a pixel-identical Tailwind port. Other page layouts are inferred from the approved functional brief and original app.py. No mock geographic markers or hardcoded KPI statistics are used.

## Design tokens
| Token | Hex |
|---|---|
| Canvas | #000000 |
| Surface | #111114 |
| Elevated | #1A1A1F |
| Border | #27272A |
| Primary | #34D399 |
| Active | #0E9F6E |
| Text | #F4F4F5 |
| Secondary | #A1A1AA |
| Information | #60A5FA |
| Warning | #EABF65 |
| Error | #EF7070 |

Inter and Noto Sans Lao are requested through CSS with local fallback; native Streamlit widgets may use the platform font. Native sidebar collapse and responsive columns replace the mockup's JavaScript drawer. Use restrained 8–12 px radii, borders and tabular metric numbers. Native Streamlit widgets keep keyboard behavior. CSS targets some Streamlit DOM test IDs, which may change across versions.

## Scientific semantics
| Class | V3 range | Color |
|---|---|---|
| Low | [0,50) | #D96B52 |
| Fair | [50,70) | #EABF65 |
| Good | [70,85) | #86EFAC |
| Very Good | [85,100] | #34D399 |

Good + Very Good means score >= 70, not 50. All distributions are computed from the actual prediction file; scores are not probabilities. Maps use actual latitude/longitude and sampled cells, not the Stitch SVG. ML metrics measure rule emulation, not agricultural accuracy. Preserve src/scoring.py, src/train.py, model artifacts and data unchanged.

## Layouts
Overview: compact header, disclaimer, four KPIs, map and distribution, held-out metrics and full benchmark. Map: filter toolbar, map, results table and CSV export. Simulator: climate/topography/soil form on left, results and factor chart on right; results remain visible until a new submission. Methods: model benchmark, held-out metrics, VIF, importance, weights, limitations. Data: preview and six artifact download rows. Navigation and headers are bilingual; technical labels remain mostly English, consistent with the original app's partial localization.

## Audit findings
- Stitch exports only Overview desktop and mobile, with placeholder anchors for other pages.
- Incorrect class thresholds 25/50/75 and score >= 50 for combined good classes corrected to 50/70/85 and >= 70.
- Hardcoded 52.4, 38.6%, counts and synthetic SVG points discarded; actual data used.
- Mobile mock omitted two benchmark models, held-out metrics and complete language switch. Native app retains all five benchmark rows and validation metrics.
- Remaining page designs are proposed adaptations, not approved Stitch exports.
