"""
NECROGENESIS — Fase 4, Estágio 3
Validação contra o oráculo (GenAge/CellAge) + diff de centralidade jovem vs velho.

Lógica de pentest: antes de confiar no pipeline pra achar genes DESCONHECIDOS
relacionados a aging, ele precisa recuperar os genes JÁ CONHECIDOS (GenAge/
CellAge) com taxa de acerto significativamente acima de um controle por
permutação (shuffle das idades). Se não recupera o conhecido, não serve
pra caçar o zero-day.
"""

import pandas as pd
import numpy as np
import argparse
from pathlib import Path
from scipy.stats import hypergeom


def load_oracle(genage_path: str, cellage_path: str | None = None) -> set[str]:
    """Carrega a lista curada de genes conhecidos como relacionados a aging.

    Detecta separador automaticamente (sep=None + engine='python') porque o
    GenAge costuma vir em .csv mas o CellAge vem em .tsv (tab-separated) —
    não confiar na extensão do arquivo.
    """
    genage = pd.read_csv(genage_path, sep=None, engine="python")
    print(f"      Colunas do GenAge: {genage.columns.tolist()}")
    genage_lookup = {c.lower(): c for c in genage.columns}
    gene_col = genage_lookup.get("symbol", genage.columns[0])
    oracle_genes = set(genage[gene_col].astype(str).str.upper())
    print(f"      GenAge: {len(oracle_genes)} genes (coluna usada: '{gene_col}')")

    if cellage_path:
        cellage = pd.read_csv(cellage_path, sep=None, engine="python")
        print(f"      Colunas do CellAge: {cellage.columns.tolist()}")
        # busca case-insensitive por nomes de coluna comuns antes do fallback
        candidates = ["gene_symbol", "gene_name", "symbol", "genesymbol", "gene symbol"]
        col_lookup = {c.lower(): c for c in cellage.columns}
        gene_col2 = next((col_lookup[c] for c in candidates if c in col_lookup), None)
        if gene_col2 is None:
            print(f"      [AVISO] Nenhuma coluna de símbolo reconhecida — usando fallback '{cellage.columns[0]}' (pode estar errado, confira!)")
            gene_col2 = cellage.columns[0]
        cellage_genes = set(cellage[gene_col2].astype(str).str.upper())
        print(f"      CellAge: {len(cellage_genes)} genes (coluna usada: '{gene_col2}')")
        oracle_genes |= cellage_genes

    print(f"      Oráculo combinado: {len(oracle_genes)} genes únicos")
    return oracle_genes


def hits_vs_oracle(centrality_df_full: pd.DataFrame, oracle: set[str], top_n: int = 200) -> dict:
    """Testa se os top-N genes por centralidade recuperam o oráculo além do acaso (hipergeométrico).

    IMPORTANTE (corrigido 20/08/2026): a população do teste (M) e o nº de
    "sucessos" no oráculo (n) precisam ser calculados dentro do MESMO universo
    — o conjunto de TFs que efetivamente entraram na rede. Antes esse script
    pedia --total-genes chutado à mão e usava o tamanho do oráculo inteiro
    (que inclui genes fora do espaço de TFs), o que quebrava a matemática do
    teste (dava p=1.0 sempre, teste sem sentido). Agora `centrality_df_full`
    precisa ser o ranking COMPLETO (não truncado) salvo pelo Estágio 2 —
    ele define o universo real de TFs candidatos.
    """
    universe = set(centrality_df_full["gene"].str.upper())
    top_genes = set(centrality_df_full.head(top_n)["gene"].str.upper())
    hits = top_genes & oracle

    M = len(universe)                    # população: TFs que entraram na rede
    n = len(oracle & universe)           # "sucessos" no universo: genes do oráculo QUE SÃO TFs candidatos
    N = len(top_genes)                    # amostra: top-N por centralidade
    k = len(hits)                          # sucessos observados na amostra

    pval = hypergeom.sf(k - 1, M, n, N) if n > 0 else float("nan")

    return {
        "universe_size": M,
        "oracle_in_universe": n,
        "top_n": N,
        "hits": k,
        "hit_genes": sorted(hits),
        "p_value": pval,
        "enriched": (pval < 0.05) if n > 0 else False,
    }


def diff_centrality(centrality_young: pd.DataFrame, centrality_old: pd.DataFrame, top_n: int = 50) -> pd.DataFrame:
    """Genes cuja centralidade regulatória muda mais entre jovem e velho — candidatos a 'master regulators' da transição."""
    merged = centrality_young.merge(
        centrality_old, on="gene", how="outer", suffixes=("_jovem", "_velho")
    ).fillna(0)
    merged["delta"] = merged["regulatory_centrality_velho"] - merged["regulatory_centrality_jovem"]
    merged["abs_delta"] = merged["delta"].abs()
    return merged.sort_values("abs_delta", ascending=False).head(top_n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--centrality-jovem", required=True,
                         help="CSV de centralidade COMPLETA do bin jovem (saída não-truncada do Estágio 2)")
    parser.add_argument("--centrality-velho", required=True,
                         help="CSV de centralidade COMPLETA do bin velho (saída não-truncada do Estágio 2)")
    parser.add_argument("--genage", required=True, help="CSV do GenAge (human_genes.csv baixado do site)")
    parser.add_argument("--cellage", default=None, help="CSV/TSV do CellAge (opcional)")
    parser.add_argument("--top-n", type=int, default=200, help="Quantos TFs do topo da centralidade testar contra o oráculo")
    parser.add_argument("--outdir", default="../results")
    args = parser.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    print("[1/3] Carregando oráculo")
    oracle = load_oracle(args.genage, args.cellage)

    print("[2/3] Testando enriquecimento contra oráculo (jovem e velho)")
    cent_jovem = pd.read_csv(args.centrality_jovem)
    cent_velho = pd.read_csv(args.centrality_velho)

    result_jovem = hits_vs_oracle(cent_jovem, oracle, top_n=args.top_n)
    result_velho = hits_vs_oracle(cent_velho, oracle, top_n=args.top_n)

    print(f"      Universo de TFs: {result_jovem['universe_size']} | "
          f"Oráculo dentro do universo: {result_jovem['oracle_in_universe']} genes")
    print(f"      Jovem: {result_jovem['hits']}/{result_jovem['top_n']} hits, p={result_jovem['p_value']:.4e}")
    print(f"      Velho: {result_velho['hits']}/{result_velho['top_n']} hits, p={result_velho['p_value']:.4e}")

    print("[3/3] Diff de centralidade jovem vs velho — candidatos a master regulator da transição")
    diff = diff_centrality(cent_jovem, cent_velho)
    diff.to_csv(Path(args.outdir) / "diff_jovem_vs_velho.csv", index=False)

    # Cruzar candidatos novos contra o oráculo — separa "conhecido, confirma o modelo"
    # de "novo, candidato genuíno"
    diff["ja_no_oraculo"] = diff["gene"].str.upper().isin(oracle)
    novos_candidatos = diff[~diff["ja_no_oraculo"]]
    ja_conhecidos = diff[diff["ja_no_oraculo"]]

    print(f"\n      Top mudanças de centralidade: {len(ja_conhecidos)} já no oráculo (validação),")
    print(f"      {len(novos_candidatos)} candidatos NOVOS (não catalogados em GenAge/CellAge)")

    diff.to_csv(Path(args.outdir) / "diff_jovem_vs_velho_anotado.csv", index=False)

    if not (result_jovem["enriched"] or result_velho["enriched"]):
        print("\n[AVISO] Nenhum bin mostrou enriquecimento significativo contra o oráculo.")
        print("Isso é um sinal de alerta — considerar null result nesta fase antes de")
        print("avançar pro TTN/GNN. Documentar honestamente, igual L.I.M.E.N.")

    print("\nRecon Estágio 3 completo. Ver diff_jovem_vs_velho_anotado.csv para candidatos.")


if __name__ == "__main__":
    main()