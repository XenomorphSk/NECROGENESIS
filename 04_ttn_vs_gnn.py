"""
NECROGENESIS — Estágio 4: TTN vs GNN (adaptação do CYTOS)

ADAPTAÇÃO EXPLÍCITA DO DESIGN ORIGINAL DO CYTOS (documentar como amendment):
o CYTOS original testa TTN vs GNN prevendo x(t+1) dado x(t) em trajetórias
temporais reais do DREAM4. Não temos trajetórias — temos dois grupos etários
transversais (jovem/velho, células diferentes, não pareadas no tempo).

Adaptação: (1) hierarquia por comunidade de Louvain direto sobre a rede
GENIE3-style já validada (network_satelite_{jovem,velho}.csv), em vez de
correlação com lag temporal; (2) pares de treino via bootstrap-pseudobulk —
amostra k células do pool jovem, tira a média (=x_t), amostra k células do
pool velho, tira a média (=x_t+1), repete N vezes. TTNModel e GNNBaseline
usados SEM MODIFICAÇÃO NENHUMA — só a fonte da hierarquia e dos pares de
treino muda.

Pré-requisito: rodar este script de dentro do repositório CYTOS (ou com
CYTOS no PYTHONPATH), porque importa `cytos.ttn_model` e `cytos.gnn_baseline`
diretamente — a intenção é reaproveitar a implementação validada, não duplicar.
"""

import sys
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import community as community_louvain
import scanpy as sc
import torch


def _add_cytos_to_path():
    """Insere o path do repo CYTOS no sys.path ANTES de importar cytos.*.
    Precisa rodar antes dos imports de cytos.ttn_model/gnn_baseline, então
    fazemos um parse leve dos argv aqui em cima, fora do argparse principal."""
    cytos_path = "../CYTOS"
    if "--cytos-path" in sys.argv:
        idx = sys.argv.index("--cytos-path")
        cytos_path = sys.argv[idx + 1]
    resolved = str(Path(cytos_path).resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)
    print(f"      [setup] CYTOS path adicionado ao sys.path: {resolved}")


_add_cytos_to_path()
from cytos.ttn_model import TTNModel, train_ttn
from cytos.gnn_baseline import GNNBaseline, train_gnn


def build_graph_and_hierarchy(network_csv_paths: list[str], top_k_per_target: int = 5,
                               max_genes: int = 200, centrality_csv_paths: list[str] | None = None):
    """Constrói grafo (união das arestas TF->target de todos os CSVs de rede),
    restringe a um núcleo de `max_genes` genes mais centrais, e detecta
    comunidades via Louvain nesse subgrafo.

    A restrição de escala é necessária e honesta: o CYTOS original (TTN vs
    GNN) foi validado só até 100 genes (DREAM4, tamanhos 10 e 100). Nosso
    grafo bruto tem milhares de genes — bem fora desse regime testado. Em vez
    de forçar uma escala não-validada, restringimos ao núcleo mais central
    (usando a MESMA centralidade já validada contra o oráculo no Estágio 3),
    o que também tem a vantagem de manter os candidatos já identificados
    (Sox11, Tbx3, Cebpd etc.) dentro do subgrafo analisado.
    """
    G_full = nx.Graph()
    for path in network_csv_paths:
        net = pd.read_csv(path)
        net_top = (
            net.sort_values("importance", ascending=False)
            .groupby("target", group_keys=False)
            .head(top_k_per_target)
        )
        for _, row in net_top.iterrows():
            G_full.add_edge(row["TF"], row["target"], weight=row["importance"])

    print(f"      Grafo bruto: {G_full.number_of_nodes()} nós, {G_full.number_of_edges()} arestas "
          f"(top-{top_k_per_target} reguladores por gene-alvo, por rede)")

    if G_full.number_of_nodes() > max_genes:
        # Restringe primeiro ao maior componente conexo do grafo completo —
        # top-K por centralidade sem isso pode escolher nós espalhados sem
        # conexão entre si (testado e confirmado com dados sintéticos).
        giant_cc = max(nx.connected_components(G_full), key=len)
        G_giant = G_full.subgraph(giant_cc).copy()
        print(f"      Maior componente conexo do grafo completo: {G_giant.number_of_nodes()} nós")

        if centrality_csv_paths:
            cent_dfs = [pd.read_csv(p) for p in centrality_csv_paths]
            combined_cent = pd.concat(cent_dfs).groupby("gene")["regulatory_centrality"].max()
            cent_lookup = combined_cent.to_dict()
        else:
            print("      [AVISO] Sem CSV de centralidade — usando grau ponderado como proxy")
            cent_lookup = dict(G_giant.degree(weight="weight"))

        # Expansão gulosa conectada: começa no nó mais central presente no
        # componente gigante, e sempre adiciona o vizinho mais central da
        # fronteira atual — garante um subgrafo CONEXO por construção.
        candidates_ranked = sorted(
            [g for g in G_giant.nodes() if g in cent_lookup],
            key=lambda g: cent_lookup.get(g, 0), reverse=True,
        )
        seed = candidates_ranked[0]
        selected = {seed}
        frontier = set(G_giant.neighbors(seed))
        while len(selected) < max_genes and frontier:
            best_next = max(frontier, key=lambda g: cent_lookup.get(g, 0))
            selected.add(best_next)
            frontier.remove(best_next)
            frontier |= set(G_giant.neighbors(best_next)) - selected

        G = G_giant.subgraph(selected).copy()
        print(f"      Núcleo conectado selecionado por expansão gulosa: {G.number_of_nodes()} genes "
              f"(alvo era {max_genes}; para se a fronteira esgotar antes)")
    else:
        G = G_full

    print(f"      Grafo restrito: {G.number_of_nodes()} nós, {G.number_of_edges()} arestas, "
          f"{nx.number_connected_components(G)} componente(s) conexo(s)")

    partition = community_louvain.best_partition(G, random_state=0)
    n_communities = len(set(partition.values()))
    community_sizes = pd.Series(partition.values()).value_counts()
    print(f"      Comunidades de Louvain detectadas: {n_communities} "
          f"(tamanho mediano: {community_sizes.median():.0f}, maior: {community_sizes.max()})")

    return G, {"level_0": partition}


def bootstrap_pseudobulk_pairs(expr_a: np.ndarray, expr_b: np.ndarray, n_pairs: int,
                                k: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Gera n_pairs pares (pseudobulk jovem, pseudobulk velho) via bootstrap.
    Cada par é a média de k células amostradas com reposição de cada grupo."""
    rng = np.random.default_rng(seed)
    xa, xb = [], []
    for _ in range(n_pairs):
        idx_a = rng.choice(expr_a.shape[0], size=k, replace=True)
        idx_b = rng.choice(expr_b.shape[0], size=k, replace=True)
        xa.append(expr_a[idx_a].mean(axis=0))
        xb.append(expr_b[idx_b].mean(axis=0))
    return np.array(xa, dtype=np.float32), np.array(xb, dtype=np.float32)


def make_edge_index(G: nx.Graph, gene_to_idx: dict) -> torch.Tensor:
    edges = [(gene_to_idx[u], gene_to_idx[v]) for u, v in G.edges() if u in gene_to_idx and v in gene_to_idx]
    edges_bidirectional = edges + [(v, u) for u, v in edges]
    return torch.tensor(edges_bidirectional, dtype=torch.long).t().contiguous()


def grid_search_param_match(hierarchy: dict, gene_names: list, num_nodes: int,
                             bond_dims=(2, 3, 4, 6, 8, 10), hidden_dims=(4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048),
                             tolerance: float = 0.10) -> tuple[int, int, int, int]:
    """Busca (bond_dim, hidden_dim) cuja contagem de parâmetros TTN/GNN fique
    dentro de `tolerance` uma da outra — controle de justiça exigido pelo
    design original do CYTOS."""
    best = None
    for bond_dim in bond_dims:
        ttn_tmp = TTNModel(hierarchy, gene_names, bond_dim=bond_dim)
        ttn_params = ttn_tmp.count_parameters()
        for hidden_dim in hidden_dims:
            gnn_tmp = GNNBaseline(num_nodes=num_nodes, hidden_dim=hidden_dim, num_layers=2, architecture="GCN")
            gnn_params = gnn_tmp.count_parameters()
            diff_pct = abs(ttn_params - gnn_params) / max(ttn_params, gnn_params)
            if diff_pct <= tolerance:
                if best is None or diff_pct < best[4]:
                    best = (bond_dim, hidden_dim, ttn_params, gnn_params, diff_pct)
    if best is None:
        raise RuntimeError("Nenhuma combinação (bond_dim, hidden_dim) ficou dentro da tolerância de "
                            f"{tolerance:.0%} — considere ampliar as grades de busca.")
    return best[0], best[1], best[2], best[3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cytos-path", default="../CYTOS",
                         help="Path do repositório CYTOS (só documentativo aqui — já processado antes do argparse)")
    parser.add_argument("--h5ad-jovem", required=True)
    parser.add_argument("--h5ad-velho", required=True)
    parser.add_argument("--network-jovem", required=True)
    parser.add_argument("--network-velho", required=True)
    parser.add_argument("--top-k-per-target", type=int, default=5,
                         help="Nº de reguladores (TFs) mais fortes a manter por gene-alvo, na construção do grafo")
    parser.add_argument("--max-genes", type=int, default=200,
                         help="Restringe o grafo ao núcleo de N genes mais centrais — mantém escala validada do CYTOS (~100-300)")
    parser.add_argument("--centrality-csv", nargs="*", default=None,
                         help="CSVs de centralidade completa do Estágio 3 (usados pra escolher o núcleo de genes)")
    parser.add_argument("--n-pairs-train", type=int, default=200)
    parser.add_argument("--n-pairs-val", type=int, default=50)
    parser.add_argument("--bootstrap-k", type=int, default=20, help="Nº de células amostradas por pseudobulk")
    parser.add_argument("--n-seeds", type=int, default=5, help="Seeds independentes (pilot reduzido; original CYTOS usa 20)")
    parser.add_argument("--outdir", default="../results_ttn_gnn")
    args = parser.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    print("[1/5] Construindo grafo e hierarquia (Louvain) a partir das redes validadas")
    G, hierarchy = build_graph_and_hierarchy(
        [args.network_jovem, args.network_velho],
        top_k_per_target=args.top_k_per_target,
        max_genes=args.max_genes,
        centrality_csv_paths=args.centrality_csv,
    )
    gene_names = list(G.nodes())
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    edge_index = make_edge_index(G, gene_to_idx)

    print("[2/5] Carregando expressão jovem/velho e restringindo aos genes do grafo")
    adata_jovem = sc.read_h5ad(args.h5ad_jovem)
    adata_velho = sc.read_h5ad(args.h5ad_velho)
    for adata in (adata_jovem, adata_velho):
        adata.var_names = adata.var["feature_name"].astype(str)
        adata.var_names_make_unique()

    genes_in_both = [g for g in gene_names if g in adata_jovem.var_names and g in adata_velho.var_names]
    print(f"      {len(genes_in_both)}/{len(gene_names)} genes do grafo encontrados na expressão")
    if len(genes_in_both) < len(gene_names):
        print("      [AVISO] Alguns genes do grafo não estão na matriz de expressão — restringindo a ambos.")
        gene_names = genes_in_both
        gene_to_idx = {g: i for i, g in enumerate(gene_names)}
        G = G.subgraph(gene_names).copy()
        edge_index = make_edge_index(G, gene_to_idx)

    expr_jovem = adata_jovem[:, gene_names].X
    expr_velho = adata_velho[:, gene_names].X
    expr_jovem = expr_jovem.toarray() if hasattr(expr_jovem, "toarray") else np.asarray(expr_jovem)
    expr_velho = expr_velho.toarray() if hasattr(expr_velho, "toarray") else np.asarray(expr_velho)

    print("[3/5] Gerando pares de treino/validação via bootstrap-pseudobulk")
    x_train, x_train_next = bootstrap_pseudobulk_pairs(
        expr_jovem, expr_velho, n_pairs=args.n_pairs_train, k=args.bootstrap_k, seed=100)
    x_val, x_val_next = bootstrap_pseudobulk_pairs(
        expr_jovem, expr_velho, n_pairs=args.n_pairs_val, k=args.bootstrap_k, seed=200)

    raw_min, raw_max = x_train.min(), x_train.max()
    print(f"      Escala bruta da expressão (log1p-normalizada): min={raw_min:.3f}, max={raw_max:.3f}, "
          f"mean={x_train.mean():.3f}")
    if raw_max > 1.5:
        print(f"      [AVISO] TTNModel.leaf_embedding espera x em ~[0,1] (mapeia pra ângulo via x*pi/2 "
              f"e aplica cos/sin — projetado pra escala do DREAM4/GeneNetWeaver). Nossa expressão "
              f"log1p vai até {raw_max:.2f}, o que causa aliasing na codificação periódica. "
              f"Normalizando via min-max pro intervalo [0,1] antes de treinar.")

    # Normalização min-max por gene, ajustada nos dados de treino (jovem+velho
    # combinados) e aplicada de forma consistente a treino e validação — evita
    # vazamento de informação da validação pro ajuste da escala.
    combined_train = np.concatenate([x_train, x_train_next], axis=0)
    gene_min = combined_train.min(axis=0, keepdims=True)
    gene_max = combined_train.max(axis=0, keepdims=True)
    gene_range = np.where(gene_max - gene_min > 1e-8, gene_max - gene_min, 1.0)

    def normalize(x):
        return np.clip((x - gene_min) / gene_range, 0.0, 1.0).astype(np.float32)

    x_train, x_train_next = normalize(x_train), normalize(x_train_next)
    x_val, x_val_next = normalize(x_val), normalize(x_val_next)
    print(f"      Escala pós-normalização: min={x_train.min():.3f}, max={x_train.max():.3f}")

    x_train_t, x_train_next_t = torch.tensor(x_train), torch.tensor(x_train_next)
    x_val_t, x_val_next_t = torch.tensor(x_val), torch.tensor(x_val_next)
    print(f"      Treino: {x_train_t.shape} | Validação: {x_val_t.shape}")

    print("[4/5] Buscando (bond_dim, hidden_dim) parameter-matched (tolerância 10%)")
    bond_dim, hidden_dim, ttn_params, gnn_params = grid_search_param_match(
        hierarchy, gene_names, num_nodes=len(gene_names))
    print(f"      bond_dim={bond_dim} (TTN: {ttn_params} params) | "
          f"hidden_dim={hidden_dim} (GNN: {gnn_params} params) | "
          f"diff={abs(ttn_params-gnn_params)/max(ttn_params,gnn_params):.1%}")

    print(f"[5/5] Treinando TTN e GNN em {args.n_seeds} seeds "
          f"(pilot reduzido — CYTOS original usa 20 seeds)")

    # Baseline trivial: prevê a média de x_train_next por gene, ignorando
    # completamente a entrada. Se TTN/GNN não baterem esse baseline por uma
    # margem clara, isso é sinal de que não estão usando a estrutura de
    # forma nenhuma — só aprendendo a "prever a média", o que tornaria a
    # comparação TTN-vs-GNN sem sentido (estariam comparando ruído residual
    # em torno da mesma solução trivial, não capacidade estrutural real).
    trivial_pred = x_train_next_t.mean(dim=0, keepdim=True).expand_as(x_val_next_t)
    trivial_mse = torch.nn.functional.mse_loss(trivial_pred, x_val_next_t).item()
    print(f"      Baseline trivial (prevê média de x_train_next, ignora input): MSE={trivial_mse:.4e}")

    rows = []
    for seed in range(args.n_seeds):
        ttn = TTNModel(hierarchy, gene_names, bond_dim=bond_dim)
        r_ttn = train_ttn(ttn, x_train_t, x_train_next_t, x_val_t, x_val_next_t, seed=seed)

        gnn = GNNBaseline(num_nodes=len(gene_names), hidden_dim=hidden_dim, num_layers=2, architecture="GCN")
        r_gnn = train_gnn(gnn, x_train_t, x_train_next_t, x_val_t, x_val_next_t,
                           edge_index, num_nodes=len(gene_names), seed=seed)

        rows.append({
            "seed": seed,
            "ttn_val_mse": r_ttn["best_val_mse"], "ttn_diverged": r_ttn["diverged"],
            "gnn_val_mse": r_gnn["best_val_mse"], "gnn_diverged": r_gnn["diverged"],
            "trivial_mse": trivial_mse,
            "ttn_params": ttn_params, "gnn_params": gnn_params,
        })
        print(f"      seed {seed}: TTN mse={r_ttn['best_val_mse']:.4e} | GNN mse={r_gnn['best_val_mse']:.4e} "
              f"| trivial={trivial_mse:.4e}")

    results = pd.DataFrame(rows)
    results.to_csv(Path(args.outdir) / "ttn_vs_gnn_results.csv", index=False)

    valid = results[~results["ttn_diverged"] & ~results["gnn_diverged"]]
    if len(valid) >= 5:
        from scipy.stats import wilcoxon
        stat, pval = wilcoxon(valid["ttn_val_mse"], valid["gnn_val_mse"])
        print(f"\nWilcoxon pareado (TTN vs GNN, N={len(valid)} seeds): p={pval:.4e}")
    else:
        print(f"\n[AVISO] Só {len(valid)} seeds válidas (sem divergência) — "
              "poucas pra teste de Wilcoxon confiável. Considere mais seeds.")

    print(f"\nMSE médio — TTN: {results['ttn_val_mse'].mean():.4e} | GNN: {results['gnn_val_mse'].mean():.4e} "
          f"| Trivial (só média): {trivial_mse:.4e}")
    if results['gnn_val_mse'].mean() >= trivial_mse * 0.95:
        print("      [AVISO CRÍTICO] GNN não bateu o baseline trivial por margem clara — "
              "suspeita de que está apenas aprendendo a média, não usando a estrutura do grafo. "
              "Interpretar a comparação TTN-vs-GNN com cautela extrema.")
    if results['ttn_val_mse'].mean() >= trivial_mse * 0.95:
        print("      [AVISO CRÍTICO] TTN também não bateu o baseline trivial por margem clara — mesma ressalva acima.")
    print(f"MSE/parâmetro — TTN: {results['ttn_val_mse'].mean()/ttn_params:.4e} | "
          f"GNN: {results['gnn_val_mse'].mean()/gnn_params:.4e}")
    print(f"\nResultados salvos em {args.outdir}/ttn_vs_gnn_results.csv")


if __name__ == "__main__":
    main()