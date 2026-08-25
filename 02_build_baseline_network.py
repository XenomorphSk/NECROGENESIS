"""
NECROGENESIS — Fase 4, Estágio 2 (v2 — sem arboreto/dask)
Construção da rede de regulação gênica baseline, por bin de idade,
antes de subir pro TTN/GNN.

NOTA DE MUDANÇA (20/08/2026): a implementação original usava arboreto
(GRNBoost2), mas essa lib está sem manutenção há anos e quebra com
versões atuais de dask/distributed (bug "diagnostics_port" e depois
"Must supply at least one delayed object" — incompatibilidades em
cascata, documentadas em issues abertas no GitHub do arboreto/pySCENIC
sem correção definitiva). Em vez de brigar com pinning de dependências
frágeis, reimplementamos o algoritmo core diretamente:

Para cada gene-alvo, treina um RandomForestRegressor usando os genes da
lista de TFs como preditores da expressão do alvo. A importância de
cada feature (TF) na árvore vira o peso da aresta TF -> alvo. Isso é
essencialmente o método GENIE3 (Huynh-Thu et al. 2010), do qual GRNBoost2
é uma variante otimizada — mesma lógica central (ensemble de árvores +
feature importance como proxy de influência regulatória), só que sem
a camada de infraestrutura distribuída que estava causando os erros.

Motivo do baseline primeiro: se o baseline já não separa jovem/velho de
forma nenhuma, o problema pode estar na escolha de tecido ou QC — não faz
sentido gastar TTN/GNN em cima de um sinal que nem o baseline captura.
"""

import scanpy as sc
import anndata as ad
import pandas as pd
import numpy as np
import argparse
import time
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from joblib import Parallel, delayed


def use_gene_symbols(adata: ad.AnnData) -> ad.AnnData:
    """Troca o índice de var de feature_id (Ensembl) para feature_name (símbolo MGI).

    Necessário porque o census usa Ensembl ID como var_names por padrão, mas
    listas de TF (como allTFs_mm.txt do pySCENIC) usam símbolos MGI. Sem essa
    troca, o cruzamento entre tf_names e as colunas da matriz dá zero match.
    """
    print("      Trocando var_names: feature_id (Ensembl) -> feature_name (símbolo MGI)")
    before = adata.n_vars
    adata.var_names = adata.var["feature_name"].astype(str)
    adata.var_names_make_unique()
    dup_count = (adata.var["feature_name"].astype(str).value_counts() > 1).sum()
    if dup_count > 0:
        print(f"      [AVISO] {dup_count} símbolos duplicados encontrados — sufixados com -1, -2 etc pelo scanpy")
    print(f"      {before} genes mantidos, agora indexados por símbolo")
    return adata


def load_tf_list(path: str) -> list[str]:
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def fit_one_target(target_gene: str, expr: pd.DataFrame, tf_names: list[str],
                    n_estimators: int = 500, seed: int = 0) -> list[tuple]:
    """Treina um RandomForest prevendo target_gene a partir dos TFs (exceto ele mesmo)."""
    predictors = [tf for tf in tf_names if tf != target_gene]
    if not predictors:
        return []
    X = expr[predictors].values
    y = expr[target_gene].values
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_features="sqrt",
        n_jobs=1,  # paralelismo já vem do Parallel externo, por gene
        random_state=seed,
    )
    model.fit(X, y)
    importances = model.feature_importances_
    return [(tf, target_gene, imp) for tf, imp in zip(predictors, importances)]


def filter_min_detection(adata: ad.AnnData, min_frac: float = 0.05) -> ad.AnnData:
    """Remove genes detectados (nao-zero) em menos de min_frac das celulas.

    Necessario alem do QC do Estagio 1 (que usa min_cells=3, fixo e baixo
    demais pra subsets pequenos pos-filtro de tipo celular): num bin com
    234 celulas, um gene com 3 celulas nao-zero (1.3% de deteccao, 99.6%+
    de zeros) ainda passa o filtro do Estagio 1 mas produz um vetor quase
    constante -- o RandomForest nao consegue extrair sinal real dele, e
    varios desses genes ficam estatisticamente indistinguiveis entre si
    (mesma variancia, mesma media), gerando empates artificiais na
    importancia. Confirmado empiricamente: 14 genes empatados no valor
    maximo de importancia no musculo-velho (N=234), todos com variancia
    identica de 0.006536 e 99.6% de zeros.
    """
    n_cells = adata.n_obs
    min_cells = max(1, int(min_frac * n_cells))
    before = adata.n_vars
    sc.pp.filter_genes(adata, min_cells=min_cells)
    print(f'      Filtro de deteccao minima ({min_frac:.0%} das celulas, >= {min_cells} celulas): '
          f'{before} -> {adata.n_vars} genes')
    return adata


def select_hvg(adata: ad.AnnData, n_top: int = 2000) -> list[str]:
    """Seleciona os genes mais variáveis (HVG) para focar a busca de genes-alvo.

    Não é só otimização de performance: genes com baixa variância entre células
    não carregam sinal pra transição jovem->velho de qualquer forma. É prática
    padrão em pipelines de inferência de rede regulatória (SCENIC etc) rodar
    sobre o subset de HVG em vez do transcriptoma inteiro. Limitação a registrar:
    um "master regulator" cuja atividade muda sem grande mudança de expressão
    (regulação pós-traducional, por exemplo) pode escapar desse filtro — é uma
    limitação conhecida de qualquer método baseado em expressão.
    """
    print(f"      Selecionando top {n_top} genes mais variáveis (HVG)")
    adata_hvg = adata.copy()
    sc.pp.highly_variable_genes(adata_hvg, n_top_genes=n_top)
    hvg_genes = adata_hvg.var_names[adata_hvg.var["highly_variable"]].tolist()
    print(f"      {len(hvg_genes)} HVG selecionados de {adata.n_vars} genes totais")
    return hvg_genes


def build_network(expr: pd.DataFrame, tf_names: list[str], target_genes: list[str] | None = None,
                   n_jobs: int = -1, n_estimators: int = 500) -> pd.DataFrame:
    """Roda a inferência GENIE3-style. `expr` deve conter TODAS as colunas de
    TF (usadas como preditores) — só a lista de genes-alvo pode ser reduzida
    (via `target_genes`), nunca a matriz em si, ou os TFs somem como preditores."""
    if target_genes is None:
        target_genes = list(expr.columns)
    print(f"      {len(target_genes)} genes-alvo x {len(tf_names)} TFs candidatos, "
          f"{expr.shape[0]} células, n_estimators={n_estimators}")

    t0 = time.time()
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(fit_one_target)(g, expr, tf_names, n_estimators) for g in target_genes
    )
    elapsed = time.time() - t0
    print(f"      Concluído em {elapsed:.1f}s")

    flat = [row for sub in results for row in sub]
    network = pd.DataFrame(flat, columns=["TF", "target", "importance"])
    return network


def compute_centrality(network: pd.DataFrame) -> pd.DataFrame:
    """Calcula centralidade (soma de importância como regulador) por TF — ranking COMPLETO,
    sem truncar. O corte de top-N fica a cargo de quem consome esse arquivo (Estágio 3),
    porque o ranking completo também serve como universo de TFs pro teste de enriquecimento."""
    centrality = (
        network.groupby("TF")["importance"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"TF": "gene", "importance": "regulatory_centrality"})
    )
    return centrality


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help=".h5ad de um bin de idade (saída do estágio 1)")
    parser.add_argument("--label", required=True, help="rótulo do bin, ex: jovem / meia_idade / velho")
    parser.add_argument("--tf-list", required=True, help="Lista de fatores de transcrição (um símbolo por linha)")
    parser.add_argument("--n-estimators", type=int, default=100, help="Árvores por RandomForest (menor = mais rápido)")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Processos paralelos (-1 = todos os núcleos)")
    parser.add_argument("--min-detect-frac", type=float, default=0.05,
                         help="Fracao minima de celulas em que um gene precisa ser detectado")
    parser.add_argument("--n-hvg", type=int, default=2000,
                         help="Nº de genes mais variáveis (HVG) a usar como alvo. 0 = usar todos os genes (lento).")
    parser.add_argument("--max-genes", type=int, default=None,
                         help="Opcional: limitar nº de genes-alvo além do HVG (debug/teste rápido)")
    parser.add_argument("--outdir", default="../results")
    args = parser.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Carregando {args.input}")
    adata = sc.read_h5ad(args.input)
    adata = use_gene_symbols(adata)

    print(f"[2/4] Carregando lista de TFs de {args.tf_list}")
    tf_names_all = load_tf_list(args.tf_list)
    tf_names = [tf for tf in tf_names_all if tf in adata.var_names]
    print(f"      TFs na lista: {len(tf_names_all)} | TFs encontrados na matriz: {len(tf_names)}")
    if len(tf_names) < 50:
        print("      [AVISO] Interseção muito baixa entre tf_names e a matriz — confira nomenclatura antes de seguir.")
        return

    adata = filter_min_detection(adata, min_frac=args.min_detect_frac)
    before_tf = len(tf_names)
    tf_names = [tf for tf in tf_names if tf in adata.var_names]
    print(f'      TFs apos filtro de deteccao minima: {before_tf} -> {len(tf_names)}')
    expr = adata.to_df()
    if args.n_hvg > 0:
        target_genes = select_hvg(adata, n_top=args.n_hvg)
    else:
        target_genes = list(expr.columns)

    if args.max_genes:
        print(f"      [DEBUG] Limitando a {args.max_genes} genes-alvo (a partir do conjunto HVG) pra teste rápido")
        target_genes = target_genes[:args.max_genes]

    print(f"[3/4] Construindo rede baseline ({args.label})")
    network = build_network(expr, tf_names, target_genes=target_genes, n_jobs=args.n_jobs, n_estimators=args.n_estimators)
    network.to_csv(Path(args.outdir) / f"network_{args.label}.csv", index=False)

    print(f"[4/4] Calculando centralidade regulatória completa ({args.label})")
    centrality = compute_centrality(network)
    centrality.to_csv(Path(args.outdir) / f"centrality_{args.label}.csv", index=False)

    print(f"\nRecon Estágio 2 completo para bin '{args.label}'.")
    print(f"{len(centrality)} TFs no ranking completo. Top 10 por centralidade regulatória:\n{centrality.head(10)}")


if __name__ == "__main__":
    main()