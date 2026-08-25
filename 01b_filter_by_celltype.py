"""
NECROGENESIS — Ajuste pós-Estágio 3 (20/08/2026)
Filtra os bins já processados (jovem/meia_idade/velho, já restritos a fêmea)
por um único tipo celular, pra eliminar o confundidor de composição de tecido
identificado no diff jovem-vs-velho (mesenchymal stem cell salta de 41%->57%,
T/B cell caem de ~18% combinado pra ~3.4% entre os bins — mudança de mistura
celular grande o bastante pra dominar qualquer "rewiring regulatório" que
tentássemos atribuir a uma célula específica).

Não precisa refazer a query no census — opera direto nos .h5ad já salvos
pelo Estágio 1.
"""

import scanpy as sc
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--indir", default="../data/processed")
    parser.add_argument("--outdir", default="../data/processed")
    parser.add_argument("--tissue-label", default="Limb_Muscle")
    parser.add_argument("--sex", default="female")
    parser.add_argument("--cell-type", default="skeletal muscle satellite cell",
                         help="Valor exato de obs['cell_type'] a manter")
    args = parser.parse_args()

    labels = ["jovem", "meia_idade", "velho"]
    for label in labels:
        in_path = Path(args.indir) / f"{args.tissue_label}_{args.sex}_{label}.h5ad"
        print(f"[{label}] Carregando {in_path}")
        adata = sc.read_h5ad(in_path)

        before = adata.n_obs
        sub = adata[adata.obs["cell_type"] == args.cell_type].copy()
        print(f"      {before} -> {sub.n_obs} células (cell_type == '{args.cell_type}')")

        out_path = Path(args.outdir) / f"{args.tissue_label}_{args.sex}_{args.cell_type.replace(' ', '_')}_{label}.h5ad"
        sub.write(out_path)
        print(f"      -> {out_path}")

    print("\nFiltragem por tipo celular completa.")


if __name__ == "__main__":
    main()
