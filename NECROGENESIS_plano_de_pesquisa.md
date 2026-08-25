# NECROGENESIS
### Caçada pela API Biológica do Envelhecimento — Plano de Pesquisa v1

> "Eles venceram a morte virando metal. Nós vamos vencer a decadência sem sair da carne."

---

## 0. Manifesto

Envelhecimento não é uma força mística — é um sistema com estado, com transições, e (hipótese central deste projeto) com uma **topologia de rede regulatória que se degrada de forma previsível**. Se é um sistema, tem superfície de ataque. Se tem superfície de ataque, tem uma API — um conjunto mínimo de nós/interações cuja manipulação empurra o sistema de um estado (jovem/homeostático) para outro (senescente/patológico).

O objetivo do NECROGENESIS não é "curar o envelhecimento" em v1 — é **enumerar honestamente o que já foi mapeado, identificar os gaps reais de conhecimento, e usar o CYTOS (TTN vs GNN) para caçar assinaturas topológicas ainda não documentadas** na transição para senescência.

Metodologia: pentest aplicado à biologia. Recon → enumeration → gap analysis → exploit (hipótese testável) → relatório honesto (positivo ou null).

---

## 1. Fase 1 — RECON: Mapa de Superfície de Ataque

Baseado nos 12 Hallmarks of Aging (López-Otín et al., atualizado 2023) + revisões de 2025-2026. Cada hallmark = uma "CVE" candidata, com status de exploit conhecido.

| # | Hallmark | Categoria | Intervenções já testadas | Status | "CVE" ainda aberta? |
|---|----------|-----------|---------------------------|--------|----------------------|
| 1 | Instabilidade genômica | Primário | Reparo de DNA assistido, antioxidantes-alvo | Pré-clínico, fraco em humano | Sim — sem exploit robusto |
| 2 | Encurtamento de telômeros | Primário | Ativadores de telomerase (TA-65), terapia gênica | Controverso — risco oncogênico | Sim — trade-off não resolvido |
| 3 | Alterações epigenéticas | Primário | Reprogramação parcial (fatores Yamanaka OSK), relógios epigenéticos | **Exploit ativo** — Retro/NewLimit, Altos Labs | Parcialmente — dosagem/segurança em aberto |
| 4 | Perda de proteostase | Primário | Chaperonas, indutores de autofagia | Pré-clínico | Sim |
| 5 | Autofagia/macroautofagia desregulada | Primário (split 2023) | Rapamicina, espermidina | **Exploit ativo** — mTOR bem validado | Parcial — janela terapêutica |
| 6 | Desregulação da percepção de nutrientes (mTOR/AMPK/sirtuínas) | Antagonista | Rapamicina, metformina, restrição calórica | **Exploit mais maduro do campo** | Otimização de combinação ainda aberta |
| 7 | Disfunção mitocondrial | Antagonista | NAD+ boosters (NMN/NR), transplante mitocondrial | Clínico inicial | Sim — resposta heterogênea não explicada |
| 8 | Senescência celular | Antagonista | Senolíticos (dasatinib+quercetina, fisetina), senomórficos, "senoreverse" (2025, Ji et al.) | **Exploit ativo e crescendo** | Sim — seletividade tecido-específica |
| 9 | Exaustão de células-tronco | Integrativo | Terapias regenerativas, fatores sistêmicos (parabiose-derivados) | Pré-clínico | Sim |
| 10 | Alteração na comunicação intercelular | Integrativo | Vesículas extracelulares, moduladores de crosstalk órgão-órgão | Muito imaturo | **Alto potencial** |
| 11 | Disbiose / inflammaging | Integrativo | Moduladores de microbioma, anti-inflamatórios geroprotetores | Emergente | Sim |
| 12 | Comunicação neuro-imune-endócrina alterada | Integrativo (proposto recentemente) | Poucos estudos | Muito imaturo | **Alto potencial** |

**Achado de recon crítico:** paper recente (*Nature Aging*, 2026) já aplica um framework de **medicina de rede** (proximidade no interactome humano) para repurposing de drogas por hallmark — usando topologia de rede para achar candidatos farmacológicos. Isso é adjacente ao que queremos fazer, mas com uma diferença chave que vira nossa hipótese central (ver Fase 3).

---

## 2. Fase 2 — Gap Analysis

O que já está ocupado vs. o que está livre:

| Abordagem | Já existe? | Quem fez | O gap do NECROGENESIS |
|---|---|---|---|
| Proximidade de rede (network proximity) para repurposing de drogas | Sim | Nature Aging 2026, Do Valle et al. | Eles usam a rede pra achar **drogas**, não pra achar a **assinatura estrutural da transição** em si |
| Relógios epigenéticos (idade biológica via metilação) | Sim, maduro | Horvath, GrimAge, etc | Não usa topologia de rede regulatória — usa metilação isolada |
| Comparação de arquiteturas de ML (TTN vs GNN) em redes de regulação gênica **especificamente correlacionada com idade** | **Não encontrado na literatura até o momento** | — | **Este é o slot vazio** |

**Hipótese central (pré-registrada, testável, falseável):**

> H1: Redes de regulação gênica inferidas a partir de dados de expressão estratificados por idade exibem uma assinatura topológica distinta e reproduzível na transição para o fenótipo senescente, detectável comparativamente por Tensor Train Networks e Graph Neural Networks — e essa assinatura aponta para "master regulators" ainda não priorizados como alvos terapêuticos nos estudos de repurposing existentes.

**Critério de falseabilidade definido ANTES de rodar:** se TTN e GNN não convergirem em nós de alta centralidade/influência estatisticamente distintos entre grupos jovem/velho (comparado a shuffling/permutação de controle), H1 é rejeitada e isso é reportado como null result — igual você fez no L.I.M.E.N.

---

## 3. Fase 3 — Datasets (a "superfície de fuzzing")

| Dataset | Uso | Acesso |
|---|---|---|
| **Tabula Muris Senis** | Expressão single-cell em camundongos por idade, múltiplos tecidos | Público, cellxgene/GEO |
| **GTEx** (com metadata de idade) | Expressão em tecido humano post-mortem, ampla faixa etária | Público, requer registro |
| **GenAge** (Human Ageing Genomic Resources) | Lista curada de genes já confirmados como relacionados a aging — **oráculo de validação** | Público |
| **CellAge** | Genes associados à senescência celular especificamente | Público |
| **Aging Atlas** | Multi-omics integrado (China National Genebank) | Público |

**Papel do oráculo (GenAge/CellAge):** antes de confiar no modelo para achar genes desconhecidos, ele precisa recuperar os genes já conhecidos com uma taxa de acerto estatisticamente significativa. Isso é o equivalente a rodar contra uma CVE conhecida antes de caçar zero-day — se o scanner não acha o bug documentado, não confia nele pra achar o novo.

---

## 4. Fase 4 — Onde o CYTOS se pluga

**Nota de limitação (registrada no Estágio 1 do piloto, 20/08/2026):** o dataset
Tabula Muris Senis (Limb Muscle, 10x) tem confundidor estrutural sexo × idade —
o bin de 3 meses é quase inteiramente fêmea, enquanto 18/20+ meses são
majoritariamente macho. Pra eliminar esse confundidor, o piloto restringe a
análise a fêmeas apenas (N: jovem=3550, meia_idade=1325, velho=3528, mesmo
assay 10x). **Isso significa que qualquer achado do piloto vale para fêmeas e
não deve ser generalizado para machos sem replicação independente** — extensão
futura natural é repetir com um dataset/desenho balanceado por sexo (ex:
Smart-seq2 tem 578 machos em 3 meses, mas teria que resolver o confundidor
inverso no bin velho, que lá é quase todo macho).

Arquitetura proposta (extensão do CYTOS existente):

1. **Input:** matrizes de expressão gênica estratificadas por faixa etária (jovem / meia-idade / velho), por tecido.
2. **Construção de rede:** inferência de rede de co-expressão/regulação por faixa etária (ex: WGCNA ou GRNBoost2 como baseline antes do ML pesado).
3. **Comparação de arquitetura (o diferencial do CYTOS):**
   - TTN: captura estrutura de alta dimensionalidade com compressão tensorial — testar se ele recupera padrões topológicos globais que GNN perde.
   - GNN: captura relações locais de vizinhança — testar granularidade fina de interação nó-a-nó.
4. **Output:** ranking de nós por centralidade/influência preditiva na transição jovem→velho, cruzado contra GenAge/CellAge (validação) e contra a lista de alvos já cobertos pelo paper de network medicine (Nature Aging 2026) para achar o que sobra descoberto.
5. **Relatório:** hits validados + candidatos novos + honestidade total sobre null results.

---

## 5. Próximos passos concretos

**Checkpoint de validação (Estágio 3, 20/08/2026):** o pipeline recuperou genes
já conhecidos de GenAge/CellAge no top-200 de centralidade regulatória muito
acima do acaso, nos dois bins testados (jovem: p=6.7e-06; velho: p=4.2e-07;
teste hipergeométrico, universo de 1.276 TFs candidatos, 197 genes do oráculo
dentro desse universo). **Isso valida o baseline antes de avançar pro TTN/GNN**
— o modelo não está gerando ruído, está recuperando biologia de aging real.
Achado bruto de centralidade também mostrou `Cebpd` subindo de #5 (jovem) para
#1 (velho) — consistente com a literatura de C/EBPδ/β em SASP (Hallmark #11),
e `Epas1` (HIF2A) surgindo como alto em meia_idade/velho — plausível para
Hallmark #9 (exaustão de células-tronco). Viés técnico conhecido identificado
e a ser filtrado: genes ribossomais (Rps4x, Rpl35, Rpl6, Rps10) dominam o topo
bruto em TODOS os bins — artefato comum de centralidade em redes de expressão
single-cell, não regulação real. O diff jovem-vs-velho (que cancela sinal
constante entre bins) é o método correto pra evitar esse viés.

- [ ] Baixar e explorar um subset do Tabula Muris Senis (escolher 1-2 tecidos pra piloto — sugestão: músculo esquelético ou cérebro, que têm hallmarks bem documentados)
- [ ] Rodar baseline de inferência de rede (WGCNA/GRNBoost2) antes de subir pro TTN/GNN
- [ ] Validar contra GenAge como oráculo
- [ ] Formalizar H1 em documento de pré-registro (estilo L.I.M.E.N.) antes de rodar qualquer análise definitiva
- [ ] Ler o paper completo do Nature Aging 2026 pra mapear exatamente quais alvos eles já cobriram (evitar redundância total)

---

*Documento vivo — atualizar conforme a caçada avança.*

## 6. Achados do piloto (Estágios 1-3, 20/08/2026) — EXPLORATÓRIO, NÃO CONFIRMATÓRIO

**Resumo:** após validar o baseline contra o oráculo GenAge/CellAge (enriquecimento
significativo nos dois bins, p=6.7e-06 jovem / p=4.2e-07 velho no tecido inteiro)
e identificar e controlar um confundidor de composição celular (mesenchymal stem
cell salta de 41%->57% da amostra entre jovem e velho, enquanto T/B cell caem de
~18% combinado pra ~3.4% — mudança grande o bastante pra dominar qualquer sinal
de rewiring regulatório), restringimos a análise a `skeletal muscle satellite
cell` (o tipo celular do próprio Hallmark #9 — exaustão de células-tronco).

Validação contra oráculo se manteve significativa no subset restrito
(jovem: p=6.7e-06, N=337 células; velho: p=7.9e-05, N=234 células).

**Candidatos emergentes do diff jovem-vs-velho (restrito à célula satélite):**

| Gene | Delta | Já no oráculo? | Nota |
|---|---|---|---|
| Sox11 | -2.05 | Não | Cai com idade. Literatura liga Sox11 a regeneração de tecido e manutenção de células-tronco — queda condiz com perda de capacidade regenerativa (Hallmark #9). Candidato mais forte da lista. |
| Tbx3 | +1.67 | Sim | Sobe com idade. Ligado a supressão de senescência (via Ras) na literatura. |
| Meox1 | +1.99 | Sim | Fator miogênico clássico de desenvolvimento — plausível. |
| Zfp212 | +2.23 | Não | Zinc finger pouco caracterizado — candidato genuinamente novo, sem literatura prévia que possa estar enviesando a interpretação. |
| Zfp688 | +1.99 | Não | Idem acima. |
| Anxa1 | +2.48 | Não | Ligado a função de macrófago/regeneração muscular em contexto inflamatório — plausível mas menos específico à célula satélite em si. |
| Junb, Egr1 | +1.72 / +1.69 | Sim | Immediate early genes — baixa especificidade (aparecem em quase qualquer contexto de estresse celular), tratar com cautela. |

**Nota epistemológica (pré-registro):** esses candidatos emergiram DEPOIS de ver
os dados — são hipótese-geradores, não confirmatórios. Não foram especificados
antes de rodar a análise. Validação real requer replicação em dataset/tecido
independente antes de qualquer alegação mais forte.

**Limitações registradas:** (1) restrito a fêmeas (ver nota da Fase 4); (2) N
pequeno após filtro de tipo celular (234-337 células); (3) um único tecido
(limb muscle); (4) um único par de bins comparado formalmente com significância
(jovem vs velho — meia_idade não testado contra oráculo ainda).

## 7. Estágio 4 — TTN vs GNN (adaptação do CYTOS), 20/08/2026

**Jornada completa (documentada por transparência metodológica, no espírito
do pré-registro do CYTOS):**

1. **Tentativa 1 (regressão bootstrap-pseudobulk):** pareamento aleatório
   jovem↔velho sem correspondência real — descoberto que não tinha sinal
   aprendível por construção (os dois modelos ficavam consistentemente
   PIORES que um baseline trivial de "prever a média"). Descartado.
2. **Bug encontrado durante o debug:** colapso numérico no `TTNModel`
   original — em árvores de comunidade profundas (~5+ níveis, ~20-30+
   genes/comunidade), a norma do sinal decai geometricamente através da
   composição de (produto externo + Linear sem bias, sem não-linearidade)
   em cada nível, chegando a zero float32 antes de qualquer cabeça de saída
   que dependa do embedding global. Corrigido com normalização L2 opcional
   pós-contração (`normalize_intermediate`, default False — preserva
   reprodutibilidade dos resultados já publicados no Zenodo). Patch entregue
   separadamente para aplicação em `cytos/ttn_model.py`.
3. **Tentativa 2 (classificação jovem vs velho, bem-sucedida):** reformulada
   a tarefa como classificação binária — dado um perfil pseudobulk, prever
   jovem/velho. Subclasses `TTNClassifier`/`GNNClassifier` reaproveitam a
   maquinaria pesada original (árvore de contrações / camadas GCN), só
   trocando a cabeça de saída.

**Resultado (grafo core de 200 genes por centralidade, 14 comunidades de
Louvain, parameter-matched a 0.4% de diferença — 23.614 TTN vs 23.713 GNN,
N=15 seeds):**

| Modelo | Acurácia média | Desvio padrão |
|---|---|---|
| TTN | 59.4% | ±4.5% |
| GNN | 57.3% | ±3.1% |
| Trivial (classe majoritária) | 50.0% | — |

TTN venceu em 10/15 seeds. Wilcoxon pareado: **p=0.124 — não significativo**.
Direção do efeito consistente com o achado original do CYTOS (TTN > GNN),
mas não confirmada estatisticamente nesse N. Não forçar interpretação —
registrar como achado direcional, não conclusivo. Ambos os modelos bateram
claramente o baseline trivial, confirmando que há sinal real capturável na
distinção jovem/velho via a rede core de 200 genes.

**Possível próximo passo (não executado ainda):** subir pra 30-40 seeds pra
ver se a tendência se consolida ou regride à média.

## 8. Replicação cross-tissue (pele, 20/08/2026)

**Tecido:** Skin of body (TMS, Smart-seq2) — sexo=macho (oposto do músculo,
que foi fêmea; único sexo disponível sem confundidor idade×sexo nesse
dataset — limitação: comparações entre tecidos não isolam sexo de tecido).
Célula-tronco: `keratinocyte stem cell` (análogo de `skeletal muscle
satellite cell`). Validação contra oráculo mais forte que no músculo
(jovem p=2.5e-10, velho p=6.8e-08).

**Resultado da replicação dos 5 candidatos do músculo:**

- **Cebpd: REPLICA** — sobe em centralidade nos dois tecidos (rank 90→68 na
  pele), consistente com papel tecido-agnóstico esperado de C/EBPδ em
  SASP/inflammaging (Hallmark #11). Candidato mais robusto do NECROGENESIS
  até agora — sobrevive a dois tecidos, dois sexos, e controle de
  confundidor de composição celular.
- **Zfp212: replica direção**, mas com magnitude pequena e rank médio nos
  dois tecidos — candidato mais fraco que Cebpd, mas não descartado.
- **Tbx3, Zfp688: NÃO replicam** — direção inverte na pele. Tbx3 cai a zero
  exato no bin velho da pele, mas isso coincide com taxa de zero muito mais
  alta nesse bin (11.5% dos 1290 TFs vs 2.1% no jovem — sinal de ruído de
  amostragem por N pequeno, 545 células), então a reversão pode ser
  artefato, não achado.
- **Sox11: ambíguo** — efeito muito pequeno (rank ~1100-1150 de 1290, quase
  no fundo) nos dois tecidos, não dá pra interpretar como replicação nem
  como contradição real.

**Conclusão honesta:** de 5 candidatos gerados só no músculo, 1 (`Cebpd`)
replica com confiança razoável em tecido/sexo independentes. Isso é o
resultado esperado de um processo de geração de hipóteses funcionando
corretamente — a maioria dos candidatos de um piloto não deve replicar,
e o que replica junto com embasamento de literatura tecido-agnóstica vira
prioridade real de investigação futura.

## 9. Replicação cross-tissue #2 (intestino, 20/08/2026) — revisão de prioridade

**Tecido:** Large intestine (TMS, 10x) — sexo=macho (mesma limitação da pele:
sem opção de fêmea com os três bins nesse dataset). Célula-tronco:
`intestinal crypt stem cell`. Validação forte (jovem p=1.8e-08, velho
p=1.5e-07). N pequeno pós-filtro (412/371 células) — ruído de fundo mais alto
que nos outros dois tecidos (taxa de zero 12.8%→16.7%, a maior das três).

**Tabela consolidada dos 5 candidatos, 3 tecidos:**

| Gene | Músculo | Pele | Intestino | Veredito |
|---|---|---|---|---|
| Zfp212 | sobe | sobe | sobe | **3/3 — candidato mais forte, sem viés de literatura prévia** |
| Cebpd | sobe forte | sobe | ~flat (dentro do ruído) | 2/3 — enfraquece no tecido mais ruidoso |
| Zfp688 | sobe | cai | sobe | 2/3, mas direção inconsistente |
| Tbx3 | sobe | cai a zero | cai | Músculo pode ser o outlier (2/3 tecidos concordam em queda) |
| Sox11 | cai | efeito mínimo | cai a zero | Queda-a-zero 2x em bins de N pequeno — padrão de ruído de amostragem, não achado |

**Revisão de prioridade:** `Zfp212` substitui `Cebpd` como candidato principal
do NECROGENESIS. É um zinc finger pouco caracterizado — a ausência de
literatura prévia torna essa replicação 3/3 mais informativa (não pode ser
confirmação viesada por expectativa). Próximo passo natural: investigação
funcional mais profunda desse gene especificamente (o que se sabe sobre ele,
se tem paralogos mais estudados, domínio provável de ligação a DNA/função).

## 10. Zfp212 — literatura encontrada (20/08/2026)

Busca revelou que Zfp212 NÃO é totalmente sem caracterização, como
assumido inicialmente — só não está catalogado em GenAge/CellAge como gene
de aging, apesar de ter fenótipo publicado relevante:

**Kim et al., Scientific Reports 2021** ("Loss of zinc-finger protein 212
leads to Purkinje cell death and locomotive abnormalities with phospholipase
D3 downregulation"):
- Zfp212 = fator de transcrição KRAB zinc-finger (domínios DUF3669, KRAB,
  C2H2), altamente expresso no cerebelo.
- Camundongos knockout mostram **queda de sobrevivência especificamente
  após os 20 meses de idade** — mesmo limiar do nosso bin "velho".
- Fenótipo: degeneração de células de Purkinje + déficit motor tipo-ataxia
  (neurodegeneração dependente de idade).
- Alvo direto identificado: Pld3 (fosfolipase D3), via motivo de ligação
  TATTTC no promotor.
- Confirmado pelo MGI (MGI:2682609): "mice homozygous for a null allele
  exhibit premature death, Purkinje cell degeneration, and abnormal motor
  function."

**Significado para o NECROGENESIS:** convergência entre método experimental
independente (knockout, foco em cerebelo) e método computacional
independente (inferência de rede + comparação de centralidade, três
tecidos periféricos — músculo, pele, intestino, nenhum deles neural). Zfp212
nunca foi validado como gene de aging nos bancos curados (por isso ficou de
fora do oráculo GenAge/CellAge), mas tem fenótipo de perda de função
dependente de idade bem documentado. Candidato prioritário para investigação
funcional mais aprofundada — possível próximo passo: checar se Pld3 (o alvo
conhecido de Zfp212) também aparece nas redes já construídas, o que
fortaleceria ainda mais a hipótese mecanística.

**Teste do mecanismo Zfp212->Pld3 fora do cérebro (20/08/2026): NEGATIVO.**
A aresta Zfp212->Pld3 só aparece em 1 dos 6 casos testados (intestino,
jovem), com importância 2.47e-05 — ruído de piso, não sinal. Não confirma
o mecanismo do paper de cerebelo nos tecidos periféricos testados. Isso NÃO
invalida a subida de centralidade geral do Zfp212 nos 3 tecidos (esse achado
permanece), mas mostra que o alvo regulatório real de Zfp212 fora do sistema
nervoso é uma pergunta em aberto — Pld3 provavelmente é um alvo
tecido-específico do cerebelo, não um mecanismo generalizável.

## 11. Bug de QC encontrado e corrigido + resultado final da análise de alvos

**Bug encontrado (20/08/2026):** o filtro de HVG do scanpy deixava passar
genes quase não-detectados em bins pequenos (ex: 234 células no
músculo-velho) — 14 genes com variância/média/%zeros IDÊNTICOS geravam
importância empatada artificialmente no RandomForest, contaminando o
ranking de alvos regulados por qualquer TF. Corrigido com filtro de
detecção mínima (`filter_min_detection`, min_frac=5% das células) no
Estágio 2, aplicado antes da seleção de HVG e do recálculo da lista de TFs
válidos. Após a correção, `Nap1l3` (única sobreposição de alvo encontrada
antes do fix) desapareceu — confirmando que era artefato do bug, não achado
real. `Cebpd` permaneceu no top10 do músculo-velho mesmo após o filtro mais
rigoroso (rank #5), reforçando que ele é robusto a esse problema de QC.

**Análise de alvos de Zfp212 pós-correção — sem sobreposição direta entre
tecidos.** Zero genes em comum nos top-30 alvos de Zfp212 nos três tecidos
(músculo, pele, intestino), em qualquer combinação de pares. Interpretação:
Zfp212 provavelmente não opera via um mecanismo-alvo universal — atua como
regulador que muda de alvos por contexto tecidual (padrão comum em KRAB
zinc-finger TFs, que dependem de cofatores/cromatina tecido-específicos). O
achado que se sustenta é a **subida de centralidade regulatória geral** com
a idade nos três tecidos independentes — não um mecanismo molecular único
e compartilhado. Investigação funcional mais profunda exigiria checar se os
alvos, apesar de diferentes gene a gene, convergem em categorias funcionais
compartilhadas (ex: ciclo celular/senescência — Cdkn2aip e E2f6 aparecem no
músculo, mas isso não foi testado formalmente via enriquecimento GO ainda).

## 12. Segundo paper sobre Zfp212 — integridade genômica (20/08/2026)

**Achado maior:** localizado um segundo paper, independente do primeiro
(cerebelo/Pld3), sobre função de Zfp212/ZNF212:

**"ZNF212 promotes genomic integrity through direct interaction with
TRAIP"** — ZNF212 interage diretamente com TRAIP (E3 ubiquitina ligase de
resposta a estresse replicativo/reparo de crosslinks). Células-tronco
embrionárias de camundongo com Zfp212 nocauteado: sensíveis a MMC e CPT
(agentes de dano de DNA), capacidade reduzida de troca entre cromátides
irmãs (SCE, marcador de reparo por recombinação homóloga). Zfp212 é
epistático a Traip na mesma via de reparo.

**Convergência com nossos achados:** os alvos de Zfp212 no músculo-velho
(pós-correção de QC) incluem Wee1 (checkpoint G2/M de dano de DNA),
Cdkn2aip (via CDKN2A/p16, senescência ligada a dano de DNA), E2f6
(repressor de ciclo celular) — tematicamente consistentes com a função de
integridade genômica documentada experimentalmente, apesar de descoberta de
forma totalmente independente (inferência de rede vs. biologia molecular).
Hipótese revisada: Zfp212 pode ligar diretamente ao **Hallmark #1
(instabilidade genômica)** — função quase-housekeeping que explicaria por
que sua centralidade regulatória sobe nos 3 tecidos (necessidade universal
de manutenção genômica) mesmo sem alvo transcricional específico
compartilhado (efetores tecido-específicos por contexto de cromatina).

## 13. GO enrichment nos alvos de Zfp212 — resultado NEGATIVO (20/08/2026)

Testado formalmente (gseapy/Enrichr, GO_Biological_Process_2023 +
GO_Cellular_Component_2023, top-50 alvos por tecido). **Nenhum termo
significativo em nenhum dos três tecidos** (todos p-ajustado > 0.08).

Músculo: termos do topo (não-significativos) batem tematicamente com a
hipótese do paper TRAIP — "G2/M Transition" e "Mitotic DNA Damage Checkpoint
Signaling" (Wee1, Cdk2) — mas com sobreposição de só 2 genes e p=0.16, não
passa correção. Pele e intestino: termos do topo sem relação temática
nenhuma com ciclo celular/dano de DNA (morfogênese neuronal, transporte de
colesterol) — nenhuma convergência.

**Correção de rota epistemológica:** a leitura anterior (seção 12), de que
os nomes dos alvos do músculo "bateriam" com a função de integridade
genômica documentada para Zfp212, foi pattern-matching informal — o teste
estatístico formal não sustenta isso como achado robusto. Mantém-se válido:
(1) a subida de centralidade geral do Zfp212 nos 3 tecidos (achado mais
sólido do projeto); (2) a existência de dois papers independentes
documentando função de Zfp212 em aging/integridade genômica (fato da
literatura, não descoberta nossa). NÃO se sustenta: a hipótese de que os
alvos transcricionais específicos que inferimos convergem tematicamente
entre tecidos ou remontam ao mecanismo TRAIP — isso continua sem confirmação
estatística.

**Limitação a registrar:** N pequeno de genes testados por lista (50) e N
pequeno de células por bin (234-545) limitam poder estatístico do
enriquecimento — um resultado negativo aqui não encerra a possibilidade,
mas também não confirma nada além do que já sabíamos antes de rodar esse
teste.

## 14. Checagem cross-species (humano) — resultado NÃO CONFIRMATÓRIO (20/08/2026)

Localizado paper peer-reviewed (PNAS, Rosenkrantz et al., "ZNF91 is an
endogenous repressor..." sobre XDP) que testou ZNF212 (junto de outros ~10-18
genes ZNF) contra dados de idade humanos (10K Immunomes, sangue; GTEx,
cérebro). MAS: ZNF212 foi usado como **gene controle negativo** nesse
estudo — o objetivo dos autores era mostrar que a queda de ZNF91 com a idade
é ESPECÍFICA dele, e o resultado reportado é que nenhum dos genes de
controle (incluindo ZNF212) mostrou correlação significativa com idade em
sangue. Não temos a direção/p-valor específico de ZNF212 isoladamente — só
que, coletivamente, os "genes aleatórios" de comparação não replicaram o
padrão de ZNF91.

**Interpretação honesta:** isso NÃO confirma nem desconfirma nossa hipótese
(Zfp212 subindo com idade em tecidos periféricos de camundongo) — é
inconclusivo pra esse propósito específico: (1) espécie diferente (humano
vs camundongo); (2) tecido diferente (sangue total vs músculo/pele/
intestino específicos, tipo celular restrito); (3) o estudo não teve poder
desenhado pra detectar um efeito pequeno em ZNF212 especificamente (n=18
genes testados como grupo, não individualmente destacados). Fica registrado
como busca genuína que não trouxe confirmação — não forçar interpretação
positiva de um resultado que na verdade foi projetado como controle
negativo em outro estudo.