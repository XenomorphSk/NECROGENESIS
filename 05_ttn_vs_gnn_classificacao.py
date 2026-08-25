"""
NECROGENESIS — Estágio 4b: TTN vs GNN como classificadores (jovem vs velho)

Substitui o Estágio 4a (regressão bootstrap-pseudobulk), que não tinha sinal
aprendível por construção (pareamento aleatório jovem<->velho sem
correspondência real). Aqui a tarefa é bem-posta: dado o perfil de expressão
de uma amostra pseudobulk (bootstrap de células de UM grupo), prever se é
jovem ou velho — tarefa que sabemos ter sinal real (Estágios 2-3 já validaram
diferenças genuínas entre os grupos).

Requer o patch de normalização em cytos/ttn_model.py (ver
PATCH_ttn_model_normalizacao.md) — sem ele, a TTNClassifier tem gradiente
morto em comunidades profundas (~5+ níveis), documentado e testado
separadamente antes deste script.

Reaproveita build_graph_and_hierarchy do Estágio 4a (04_ttn_vs_gnn.py).
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scanpy as sc


def _add_cytos_to_path():
    cytos_path = "../CYTOS"
    if "--cytos-path" in sys.argv:
        idx = sys.argv.index("--cytos-path")
        cytos_path = sys.argv[idx + 1]
    resolved = str(Path(cytos_path).resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)
    print(f"      [setup] CYTOS path adicionado ao sys.path: {resolved}")


_add_cytos_to_path()
from cytos.ttn_model import TTNModel, leaf_embedding
from torch_geometric.nn import GCNConv, GATConv


def build_graph_and_hierarchy(network_csv_paths, top_k_per_target=5, max_genes=200, centrality_csv_paths=None):
    import networkx as nx
    import community as community_louvain

    G_full = nx.Graph()
    for path in network_csv_paths:
        net = pd.read_csv(path)
        net_top = net.sort_values("importance", ascending=False).groupby("target", group_keys=False).head(top_k_per_target)
        for _, row in net_top.iterrows():
            G_full.add_edge(row["TF"], row["target"], weight=row["importance"])
    print(f"      Grafo bruto: {G_full.number_of_nodes()} nós, {G_full.number_of_edges()} arestas")

    if G_full.number_of_nodes() > max_genes:
        giant_cc = max(nx.connected_components(G_full), key=len)
        G_giant = G_full.subgraph(giant_cc).copy()
        if centrality_csv_paths:
            cent_dfs = [pd.read_csv(p) for p in centrality_csv_paths]
            combined_cent = pd.concat(cent_dfs).groupby("gene")["regulatory_centrality"].max()
            cent_lookup = combined_cent.to_dict()
        else:
            cent_lookup = dict(G_giant.degree(weight="weight"))
        candidates_ranked = sorted([g for g in G_giant.nodes() if g in cent_lookup],
                                    key=lambda g: cent_lookup.get(g, 0), reverse=True)
        seed = candidates_ranked[0]
        selected = {seed}
        frontier = set(G_giant.neighbors(seed))
        while len(selected) < max_genes and frontier:
            best_next = max(frontier, key=lambda g: cent_lookup.get(g, 0))
            selected.add(best_next)
            frontier.remove(best_next)
            frontier |= set(G_giant.neighbors(best_next)) - selected
        G = G_giant.subgraph(selected).copy()
    else:
        G = G_full

    print(f"      Grafo restrito: {G.number_of_nodes()} nós, {G.number_of_edges()} arestas, "
          f"{nx.number_connected_components(G)} componente(s) conexo(s)")
    partition = community_louvain.best_partition(G, random_state=0)
    print(f"      Comunidades: {len(set(partition.values()))}")
    return G, {"level_0": partition}


class TTNClassifier(TTNModel):
    """Reaproveita a árvore de contrações da TTNModel (com normalização
    ativada — necessária, ver PATCH_ttn_model_normalizacao.md). Troca só a
    cabeça final: classificador linear no embedding global, em vez de
    expansão por gene."""

    def __init__(self, hierarchy: dict, gene_names: list, bond_dim: int = 4):
        super().__init__(hierarchy, gene_names, bond_dim, normalize_intermediate=True)
        self.classifier_head = nn.Linear(bond_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        single = x.dim() == 1
        if single:
            x = x.unsqueeze(0)
        embedded = leaf_embedding(x)
        leaf_vecs = {gene: embedded[:, self.gene_to_idx[gene], :] for gene in self.gene_names}
        community_vecs = {}
        for comm_id, (plan, root_ref) in self.community_plans.items():
            values = self._execute_plan(plan, leaf_vecs)
            vec = leaf_vecs[root_ref[1]] if root_ref[0] == "leaf" else values[root_ref[1]]
            if str(comm_id) in self.community_finalize:
                vec = self.community_finalize[str(comm_id)](vec)
            community_vecs[comm_id] = vec
        root_values = self._execute_plan(self.root_plan, community_vecs)
        global_repr = (community_vecs[self.root_ref[1]] if self.root_ref[0] == "leaf"
                       else root_values[self.root_ref[1]])
        logit = self.classifier_head(global_repr).squeeze(-1)
        if single:
            logit = logit.squeeze(0)
        return logit


class GNNClassifier(nn.Module):
    """Mesmas camadas de message-passing do GNNBaseline, com pooling global
    (média sobre nós) + cabeça de classificação."""

    def __init__(self, num_nodes: int, hidden_dim: int = 16, num_layers: int = 2, architecture: str = "GCN"):
        super().__init__()
        self.num_nodes = num_nodes
        conv_cls = GCNConv if architecture == "GCN" else GATConv
        layers = []
        in_dim = 1
        for _ in range(num_layers):
            layers.append(conv_cls(in_dim, hidden_dim))
            in_dim = hidden_dim
        self.convs = nn.ModuleList(layers)
        self.classifier_head = nn.Linear(hidden_dim, 1)

    def forward(self, x, edge_index, batch_size):
        h = x
        for conv in self.convs:
            h = F.relu(conv(h, edge_index))
        h = h.view(batch_size, self.num_nodes, -1).mean(dim=1)
        return self.classifier_head(h).squeeze(-1)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def make_batched_edge_index(edge_index, num_nodes, batch_size):
    offsets = (torch.arange(batch_size, device=edge_index.device) * num_nodes).repeat_interleave(edge_index.size(1))
    src = edge_index[0].repeat(batch_size) + offsets
    dst = edge_index[1].repeat(batch_size) + offsets
    return torch.stack([src, dst], dim=0)


def bootstrap_pseudobulk_samples(expr, n_samples, k=20, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_samples):
        idx = rng.choice(expr.shape[0], size=k, replace=True)
        out.append(expr[idx].mean(axis=0))
    return np.array(out, dtype=np.float32)


def grid_search_param_match(hierarchy, gene_names, num_nodes, bond_dims=(2, 3, 4, 6, 8, 10),
                             hidden_dims=tuple(range(4, 520, 4)), tolerance=0.10):
    best = None
    for bond_dim in bond_dims:
        ttn_tmp = TTNClassifier(hierarchy, gene_names, bond_dim=bond_dim)
        ttn_params = ttn_tmp.count_parameters()
        for hidden_dim in hidden_dims:
            gnn_tmp = GNNClassifier(num_nodes=num_nodes, hidden_dim=hidden_dim, num_layers=2, architecture="GCN")
            gnn_params = gnn_tmp.count_parameters()
            diff_pct = abs(ttn_params - gnn_params) / max(ttn_params, gnn_params)
            if diff_pct <= tolerance and (best is None or diff_pct < best[4]):
                best = (bond_dim, hidden_dim, ttn_params, gnn_params, diff_pct)
    if best is None:
        raise RuntimeError(f"Nenhuma combinação dentro de {tolerance:.0%} de tolerância.")
    return best[0], best[1], best[2], best[3]


def train_classifier(model, X_train, y_train, X_val, y_val, edge_index=None, num_nodes=None,
                      is_gnn=False, lr=0.001, epochs=200, patience=15, batch_size=16, seed=0):
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    n_train = X_train.shape[0]
    best_val_acc, best_val_loss = 0.0, float("inf")
    epochs_without_improvement = 0
    generator = torch.Generator().manual_seed(seed)

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_train, generator=generator)
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = X_train[idx], y_train[idx]
            cur_bs = xb.shape[0]
            optimizer.zero_grad()
            if is_gnn:
                batched_edge = make_batched_edge_index(edge_index, num_nodes, cur_bs)
                logits = model(xb.reshape(-1, 1), batched_edge, batch_size=cur_bs)
            else:
                logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            if is_gnn:
                batched_edge_val = make_batched_edge_index(edge_index, num_nodes, X_val.shape[0])
                val_logits = model(X_val.reshape(-1, 1), batched_edge_val, batch_size=X_val.shape[0])
            else:
                val_logits = model(X_val)
            val_loss = F.binary_cross_entropy_with_logits(val_logits, y_val).item()
            val_acc = ((val_logits > 0).float() == y_val).float().mean().item()
            if val_loss < best_val_loss - 1e-6:
                best_val_loss, best_val_acc = val_loss, val_acc
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break

    return {"best_val_acc": best_val_acc, "best_val_loss": best_val_loss}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cytos-path", default="../CYTOS")
    parser.add_argument("--h5ad-jovem", required=True)
    parser.add_argument("--h5ad-velho", required=True)
    parser.add_argument("--network-jovem", required=True)
    parser.add_argument("--network-velho", required=True)
    parser.add_argument("--centrality-csv", nargs="*", default=None)
    parser.add_argument("--top-k-per-target", type=int, default=5)
    parser.add_argument("--max-genes", type=int, default=200)
    parser.add_argument("--n-samples-per-class-train", type=int, default=150)
    parser.add_argument("--n-samples-per-class-val", type=int, default=40)
    parser.add_argument("--bootstrap-k", type=int, default=20)
    parser.add_argument("--n-seeds", type=int, default=15)
    parser.add_argument("--outdir", default="../results_ttn_gnn_classification")
    args = parser.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    print("[1/5] Construindo grafo e hierarquia (Louvain)")
    G, hierarchy = build_graph_and_hierarchy(
        [args.network_jovem, args.network_velho], top_k_per_target=args.top_k_per_target,
        max_genes=args.max_genes, centrality_csv_paths=args.centrality_csv)
    gene_names = list(G.nodes())
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    edges = [(gene_to_idx[u], gene_to_idx[v]) for u, v in G.edges()]
    edge_index = torch.tensor(edges + [(v, u) for u, v in edges], dtype=torch.long).t().contiguous()

    print("[2/5] Carregando expressão e restringindo aos genes do grafo")
    adata_jovem = sc.read_h5ad(args.h5ad_jovem)
    adata_velho = sc.read_h5ad(args.h5ad_velho)
    for adata in (adata_jovem, adata_velho):
        adata.var_names = adata.var["feature_name"].astype(str)
        adata.var_names_make_unique()
    genes_in_both = [g for g in gene_names if g in adata_jovem.var_names and g in adata_velho.var_names]
    if len(genes_in_both) < len(gene_names):
        gene_names = genes_in_both
        gene_to_idx = {g: i for i, g in enumerate(gene_names)}
        G = G.subgraph(gene_names).copy()
        edges = [(gene_to_idx[u], gene_to_idx[v]) for u, v in G.edges()]
        edge_index = torch.tensor(edges + [(v, u) for u, v in edges], dtype=torch.long).t().contiguous()
        print(f"      Restrito a {len(gene_names)} genes presentes em ambas as matrizes")

    expr_jovem = adata_jovem[:, gene_names].X
    expr_velho = adata_velho[:, gene_names].X
    expr_jovem = expr_jovem.toarray() if hasattr(expr_jovem, "toarray") else np.asarray(expr_jovem)
    expr_velho = expr_velho.toarray() if hasattr(expr_velho, "toarray") else np.asarray(expr_velho)

    print("[3/5] Gerando amostras via bootstrap-pseudobulk + normalizando escala")
    X_train_jovem = bootstrap_pseudobulk_samples(expr_jovem, args.n_samples_per_class_train, args.bootstrap_k, seed=10)
    X_train_velho = bootstrap_pseudobulk_samples(expr_velho, args.n_samples_per_class_train, args.bootstrap_k, seed=20)
    X_val_jovem = bootstrap_pseudobulk_samples(expr_jovem, args.n_samples_per_class_val, args.bootstrap_k, seed=30)
    X_val_velho = bootstrap_pseudobulk_samples(expr_velho, args.n_samples_per_class_val, args.bootstrap_k, seed=40)

    X_train = np.vstack([X_train_jovem, X_train_velho])
    y_train = np.concatenate([np.zeros(len(X_train_jovem)), np.ones(len(X_train_velho))]).astype(np.float32)
    X_val = np.vstack([X_val_jovem, X_val_velho])
    y_val = np.concatenate([np.zeros(len(X_val_jovem)), np.ones(len(X_val_velho))]).astype(np.float32)

    raw_max = X_train.max()
    print(f"      Escala bruta: max={raw_max:.3f}")
    gene_min = X_train.min(axis=0, keepdims=True)
    gene_max = X_train.max(axis=0, keepdims=True)
    gene_range = np.where(gene_max - gene_min > 1e-8, gene_max - gene_min, 1.0)
    X_train = np.clip((X_train - gene_min) / gene_range, 0, 1).astype(np.float32)
    X_val = np.clip((X_val - gene_min) / gene_range, 0, 1).astype(np.float32)

    perm_train = np.random.default_rng(0).permutation(len(X_train))
    perm_val = np.random.default_rng(1).permutation(len(X_val))
    X_train, y_train = X_train[perm_train], y_train[perm_train]
    X_val, y_val = X_val[perm_val], y_val[perm_val]

    X_train_t, y_train_t = torch.tensor(X_train), torch.tensor(y_train)
    X_val_t, y_val_t = torch.tensor(X_val), torch.tensor(y_val)
    print(f"      Treino: {X_train_t.shape} ({int(y_train.sum())} velho / {len(y_train)-int(y_train.sum())} jovem) | "
          f"Validação: {X_val_t.shape}")

    print("[4/5] Buscando (bond_dim, hidden_dim) parameter-matched")
    bond_dim, hidden_dim, ttn_params, gnn_params = grid_search_param_match(hierarchy, gene_names, len(gene_names))
    print(f"      bond_dim={bond_dim} (TTN: {ttn_params}) | hidden_dim={hidden_dim} (GNN: {gnn_params}) | "
          f"diff={abs(ttn_params-gnn_params)/max(ttn_params,gnn_params):.1%}")

    # Baseline trivial: prever a classe majoritária (aqui balanceado, então ~50%)
    trivial_acc = max(y_val.mean(), 1 - y_val.mean())
    print(f"      Baseline trivial (classe majoritária): acc={trivial_acc:.2%}")

    print(f"[5/5] Treinando TTN e GNN em {args.n_seeds} seeds")
    rows = []
    for seed in range(args.n_seeds):
        ttn = TTNClassifier(hierarchy, gene_names, bond_dim=bond_dim)
        r_ttn = train_classifier(ttn, X_train_t, y_train_t, X_val_t, y_val_t, is_gnn=False, seed=seed)

        gnn = GNNClassifier(num_nodes=len(gene_names), hidden_dim=hidden_dim, num_layers=2, architecture="GCN")
        r_gnn = train_classifier(gnn, X_train_t, y_train_t, X_val_t, y_val_t,
                                  edge_index=edge_index, num_nodes=len(gene_names), is_gnn=True, seed=seed)

        rows.append({"seed": seed, "ttn_val_acc": r_ttn["best_val_acc"], "gnn_val_acc": r_gnn["best_val_acc"],
                     "trivial_acc": trivial_acc, "ttn_params": ttn_params, "gnn_params": gnn_params})
        print(f"      seed {seed}: TTN acc={r_ttn['best_val_acc']:.2%} | GNN acc={r_gnn['best_val_acc']:.2%} "
              f"| trivial={trivial_acc:.2%}")

    results = pd.DataFrame(rows)
    results.to_csv(Path(args.outdir) / "ttn_vs_gnn_classification_results.csv", index=False)

    print(f"\nAcc média — TTN: {results['ttn_val_acc'].mean():.2%} | GNN: {results['gnn_val_acc'].mean():.2%} | "
          f"Trivial: {trivial_acc:.2%}")
    if results['ttn_val_acc'].mean() <= trivial_acc + 0.03 and results['gnn_val_acc'].mean() <= trivial_acc + 0.03:
        print("      [AVISO CRÍTICO] Nenhum modelo bateu o baseline trivial por margem clara — "
              "investigar antes de interpretar qualquer diferença TTN-vs-GNN.")
    else:
        from scipy.stats import wilcoxon
        try:
            stat, pval = wilcoxon(results["ttn_val_acc"], results["gnn_val_acc"])
            print(f"Wilcoxon pareado (TTN vs GNN, N={len(results)} seeds): p={pval:.4e}")
        except ValueError as e:
            print(f"      [AVISO] Wilcoxon não pôde ser calculado ({e}) — provavelmente diffs todas zero/idênticas.")

    print(f"\nResultados salvos em {args.outdir}/ttn_vs_gnn_classification_results.csv")


if __name__ == "__main__":
    main()