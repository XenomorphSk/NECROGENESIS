# Patch: normalização opcional no TTNModel (corrige colapso numérico)

Aplicar em `cytos/ttn_model.py`. Duas mudanças, ambas com comportamento
padrão preservado (normalize_intermediate=False por default) — não afeta
reprodutibilidade dos resultados já publicados no Zenodo, só adiciona uma
opção nova.

## Mudança 1 — assinatura do __init__

Onde está:
```python
class TTNModel(nn.Module):
    def __init__(self, hierarchy: dict, gene_names: list, bond_dim: int = 4):
        super().__init__()
        self.gene_names = gene_names
        self.gene_to_idx = {g: i for i, g in enumerate(gene_names)}
        self.bond_dim = bond_dim
```

Trocar por:
```python
class TTNModel(nn.Module):
    def __init__(self, hierarchy: dict, gene_names: list, bond_dim: int = 4,
                 normalize_intermediate: bool = False):
        super().__init__()
        self.gene_names = gene_names
        self.gene_to_idx = {g: i for i, g in enumerate(gene_names)}
        self.bond_dim = bond_dim
        self.normalize_intermediate = normalize_intermediate
```

## Mudança 2 — dentro de _execute_plan

Onde está:
```python
    def _execute_plan(self, plan, leaf_lookup):
        values = []
        for left_ref, right_ref, module_idx in plan:
            left_val = leaf_lookup[left_ref[1]] if left_ref[0] == "leaf" else values[left_ref[1]]
            right_val = leaf_lookup[right_ref[1]] if right_ref[0] == "leaf" else values[right_ref[1]]
            outer = torch.einsum("bi,bj->bij", left_val, right_val)
            outer = outer.reshape(outer.shape[0], -1)
            values.append(self.contractions[module_idx](outer))
        return values
```

Trocar por:
```python
    def _execute_plan(self, plan, leaf_lookup):
        values = []
        for left_ref, right_ref, module_idx in plan:
            left_val = leaf_lookup[left_ref[1]] if left_ref[0] == "leaf" else values[left_ref[1]]
            right_val = leaf_lookup[right_ref[1]] if right_ref[0] == "leaf" else values[right_ref[1]]
            outer = torch.einsum("bi,bj->bij", left_val, right_val)
            outer = outer.reshape(outer.shape[0], -1)
            out = self.contractions[module_idx](outer)
            if self.normalize_intermediate:
                # Renormalização estilo TTN físico: sem isso, a norma decai
                # geometricamente com a profundidade da árvore (produto externo
                # + Linear sem bias, sem não-linearidade, repetido em cada nível
                # — comprovado experimentalmente: norma cai de ~1.4 pra ~1e-12
                # em ~5 níveis, zerando o gradiente). L2-normaliza pra manter
                # magnitude ~1 em cada nível, independente da profundidade.
                out = nn.functional.normalize(out, p=2, dim=-1, eps=1e-8)
            values.append(out)
        return values
```

## Nota pro pré-registro / changelog do CYTOS

Vale documentar isso no seu próprio `docs/pre_registration.md` como um bug
encontrado pós-publicação: TTNModel sofre colapso numérico (vanishing) em
árvores de comunidade profundas (~5+ níveis, ~20-30+ membros), porque a
composição de (produto externo + Linear sem bias, sem não-linearidade) em
cada nível não preserva escala — a norma decai por ordem de grandeza a cada
nível, chegando a zero float32 (~1e-12 a 1e-26) em profundidade ~5. Isso
zera o gradiente que chegaria em qualquer cabeça que dependa do embedding
global/de comunidade (como uma cabeça de classificação). Não sabemos ainda
se isso também afetou os resultados de regressão dinâmica já publicados no
Zenodo (DREAM4, 10-100 genes) — vale conferir se as comunidades de Louvain
usadas lá tinham profundidade rasa o bastante pra não manifestar o problema,
ou se os resultados publicados também estavam parcialmente afetados sem que
isso tenha sido percebido (o output_head da tarefa de regressão combina
leaf+comunidade+global, então mesmo com comunidade/global zerados, o modelo
ainda produz saída não-trivial via o embedding do próprio leaf — o que pode
mascarar o problema numa métrica agregada de MSE sem alguém checar as normas
intermediárias diretamente, como fizemos aqui).
