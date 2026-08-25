"""
NECROGENESIS — Fase 4, Estágio 1
Carga e filtragem do Tabula Muris Senis por tecido e faixa etária.

Este script espera um arquivo .h5ad (formato AnnData) do Tabula Muris Senis,
baixado localmente (ver instruções em DOWNLOAD.md).

Piloto escolhido: músculo esquelético (Limb_Muscle), por ter hallmarks bem
documentados (perda de células-tronco satélite, disfunção mitocondrial,
inflammaging) e dataset relativamente limpo no TMS.
"""

import scanpy as sc
import anndata as ad
import numpy as np
import argparse
from pathlib import Path


# Tecido já vem filtrado na query do cellxgene-census (dataset_id específico
# de Limb muscle 10x), então não precisamos filtrar de novo aqui.
TISSUE_TARGET = "limb muscle"  # valor real na coluna 'tissue', só pra log/sanity check

# Valores REAIS confirmados em obs['development_stage'] pra esse dataset do census
# (schema Cell Ontology, não a idade solta do TMS original em meses).
# '4-week-old stage' excluído de propósito: é estágio juvenil/de desenvolvimento,
# não maturidade — misturar com aging real seria confundir crescimento com senescência.
# Filtro de sexo: no dataset 10x usado, o bin 'jovem' (3-month-old stage) é
# quase inteiramente fêmea, enquanto meia_idade/velho são majoritariamente
# macho. Sexo e idade ficam confundidos se não restringirmos. Restringindo a
# fêmea, os três bins têm N razoável e vêm do mesmo assay (10x) — ver diagnóstico
# documentado no plano de pesquisa antes de rodar isso.
SEX_FILTER = "female"

AGE_BINS = {
    "jovem": ["3-month-old stage"],
    "meia_idade": ["18-month-old stage"],
    "velho": ["20-month-old stage and over"],
}


def load_tms(h5ad_path: str) -> ad.AnnData:
    """Carrega o AnnData completo do Tabula Muris Senis (Limb muscle, 10x)."""
    print(f"[1/4] Carregando {h5ad_path} ...")
    adata = sc.read_h5ad(h5ad_path)
    print(f"      {adata.n_obs} células x {adata.n_vars} genes")
    return adata


def check_tissue(adata: ad.AnnData, tissue: str = TISSUE_TARGET) -> ad.AnnData:
    """Sanity check: confirma que o tecido já filtrado na query é o esperado."""
    print(f"[2/4] Conferindo tecido (esperado já filtrado): {tissue}")
    observed = adata.obs["tissue"].unique().tolist()
    print(f"      Valores observados em obs['tissue']: {observed}")
    if len(observed) != 1 or observed[0] != tissue:
        print(f"      [AVISO] Tecido observado difere do esperado — confira a query de origem.")
    return adata


def filter_sex(adata: ad.AnnData, sex: str = SEX_FILTER) -> ad.AnnData:
    """Restringe a um único sexo para eliminar confundidor sexo x idade (ver nota acima)."""
    print(f"[2b/4] Restringindo a sexo={sex} (confundidor identificado no diagnóstico)")
    before = adata.n_obs
    sub = adata[adata.obs["sex"] == sex].copy()
    print(f"      {before} -> {sub.n_obs} células")
    return sub


def bin_by_age(adata: ad.AnnData) -> dict[str, ad.AnnData]:
    """Separa em jovem / meia-idade / velho conforme AGE_BINS, usando development_stage."""
    print("[3/4] Binning por development_stage")
    stage_col = "development_stage"
    out = {}
    for label, stages in AGE_BINS.items():
        mask = adata.obs[stage_col].astype(str).isin(stages)
        out[label] = adata[mask].copy()
        print(f"      {label}: {out[label].n_obs} células ({stages})")
    return out


def basic_qc(adata: ad.AnnData) -> ad.AnnData:
    """QC mínimo: remove células de baixa qualidade e genes pouco expressos."""
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Caminho pro .h5ad do TMS")
    parser.add_argument("--tissue", default=TISSUE_TARGET)
    parser.add_argument("--tissue-label", default="Limb_Muscle", help="Rótulo pro nome dos arquivos de saída")
    parser.add_argument("--sex", default=SEX_FILTER, help="Sexo a restringir (elimina confundidor sexo x idade)")
    parser.add_argument("--outdir", default="../data/processed")
    args = parser.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    adata = load_tms(args.input)
    adata = check_tissue(adata, args.tissue)
    adata = filter_sex(adata, args.sex)
    adata = basic_qc(adata)
    bins = bin_by_age(adata)

    print("[4/4] Salvando bins processados")
    for label, sub in bins.items():
        out_path = Path(args.outdir) / f"{args.tissue_label}_{args.sex}_{label}.h5ad"
        sub.write(out_path)
        print(f"      -> {out_path}")

    print("\nRecon Estágio 1 completo.")


if __name__ == "__main__":
    main()