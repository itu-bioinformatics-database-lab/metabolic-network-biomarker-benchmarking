# Data

No data are distributed with this repository. All data sets used in the study are available from their original sources.

## Cancer comparisons

Tumour and adjacent normal tissue with paired transcriptomes and metabolomes from the Cancer Atlas of Metabolic Profiles
(CAMP; Benedetti et al., Nature Metabolism 2023, doi:10.1038/s42255-023-00817-8; data: Zenodo,
doi:10.5281/zenodo.7150252). The six comparisons and their original studies:

| Name | Cancer | Original study |
|---|---|---|
| breast | breast | Terunuma et al., J Clin Invest 2014 |
| ccRCC3, ccRCC4 | clear-cell renal cell carcinoma | Golkaram et al., Genome Med 2022 |
| coad | colon | Satoh et al., PNAS 2017 |
| pdac | pancreatic ductal adenocarcinoma | Zhang et al., Clin Cancer Res 2013 |
| prostat | prostate | Penney et al., Mol Cancer Res 2021 |

## Neurodegenerative comparisons

Controlled-access data from the AD Knowledge Portal (https://adknowledgeportal.synapse.org). Access must be requested
through Synapse under the data use conditions of each study.

| Study | Synapse ID | Tissue | Data used |
|---|---|---|---|
| ROSMAP | syn3219045 | dorsolateral prefrontal cortex | RNA-seq, TMT proteomics, Metabolon metabolomics |
| Mayo RNAseq | syn5550404 | temporal cortex | RNA-seq, TMT proteomics, Metabolon metabolomics |

`scripts/prepare_neuro_data.py` builds paired data sets from processed files arranged as
`data/processed_by_cohort/<cohort>/<omic>_processed.csv` (samples in rows, first column the sample identifier) and
`<omic>_metadata.csv` (columns `diagnosis`, `age`, `sex`, `pmi`, `apoe_genotype`, `braak`), where `<omic>` is
`transcriptomics`, `proteomics` or `metabolomics`. Individuals are matched across omics by sample identifier.

```bash
python scripts/prepare_neuro_data.py --neuro data/processed_by_cohort --datasets data/cancer --out data/datasets
```

## Expected input format

For each comparison `<name>`, the data folder contains:

- `geneData_<name>.csv`: one row per individual; a column `Factors` with the group (`healthy` for controls, `c` for
  cases) followed by one column per gene (HGNC symbols) with expression values (linear or log scale; detected
  automatically).
- `metabData_<name>.csv`: the same individuals in the same row order; a column `Factors` followed by one column per
  measured metabolite (names as reported by the metabolomics platform).
- optionally `covariates_<name>.csv` (`sample_id`, `age`, `sex_male`, `pmi`, `apoe_e4`, `braak`) for covariate-adjusted
  references, and `disease_groups.csv` (`cohort`, `group`) to assign comparisons to disease groups.

Proteome data sets use the same format with gene symbols as columns and the suffix `_prot` in the name.
