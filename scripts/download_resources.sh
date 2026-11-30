#!/usr/bin/env bash
# Downloads the genome-scale models and annotation tables into resources/.
# Usage: bash scripts/download_resources.sh
set -u
cd "$(dirname "$0")/.."
mkdir -p resources/models
HG="https://raw.githubusercontent.com/SysBioChalmers/Human-GEM"
MISSING=""
fetch() {  # destination url [fallback-url]
  local dest="$1"; shift
  [ -s "$dest" ] && { echo "  present     $dest"; return 0; }
  for url in "$@"; do
    if command -v curl >/dev/null 2>&1 && curl -fsSL --retry 3 --max-time 900 "$url" -o "$dest.part"; then mv "$dest.part" "$dest"; echo "  downloaded  $dest"; return 0; fi
    if command -v wget >/dev/null 2>&1 && wget -q -T 900 -O "$dest.part" "$url"; then mv "$dest.part" "$dest"; echo "  downloaded  $dest"; return 0; fi
  done
  rm -f "$dest.part"; echo "  FAILED      $dest  ($1)"; MISSING="$MISSING $dest"
}
echo "Genome-scale models"
fetch resources/models/Human-GEM_v1.0.2.yml  "$HG/v1.0.2/ModelFiles/yml/humanGEM.yml"
fetch resources/models/Human-GEM_v1.11.0.yml "$HG/v1.11.0/model/Human-GEM.yml"
fetch resources/models/Human-GEM_v2.0.0.yml  "$HG/v2.0.0/model/Human-GEM.yml"
fetch resources/models/Human-GEM_v2.1.1.yml  "$HG/v2.1.1/model/Human-GEM.yml"
fetch resources/models/Recon3D.json          "http://bigg.ucsd.edu/static/models/Recon3D.json" "https://bigg.ucsd.edu/static/models/Recon3D.json"
[ -s resources/models/Recon3D.json ] && touch resources/models/.recon3d_from_bigg
echo "Annotation tables"
fetch resources/models/genes.tsv             "$HG/v2.1.1/model/genes.tsv"
fetch resources/models/genes_v1.11.0.tsv     "$HG/v1.11.0/model/genes.tsv"
fetch resources/models/metabolites.tsv       "$HG/v2.1.1/model/metabolites.tsv"
fetch resources/hgnc_complete_set.txt        "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt" \
                                             "https://ftp.ebi.ac.uk/pub/databases/genenames/hgnc/tsv/hgnc_complete_set.txt"
fetch resources/uniprot_human.tsv            "https://rest.uniprot.org/uniprotkb/stream?format=tsv&fields=accession%2Cid%2Cgene_primary&query=%28organism_id%3A9606%29"
if [ -n "$MISSING" ]; then
  echo; echo "Some files could not be downloaded:$MISSING"; echo "Download them manually from the URLs above using the same file names."; exit 1
fi
echo "All resources are in place."
