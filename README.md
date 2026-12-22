# Plano para finalizar o artigo ELAIS-N1 (Hα, ambiente e morfologia em z ~ 0,24)

Rascunho para colar no Overleaf/Drive. Estado de referência: 16/12/2026.
Premissa: o código original (atribuição de ambiente, SCONCE, SFR, Morfometryka, Zooniverse, VAE, BPT/WHAN) pode não ser recuperável. Trabalhamos com catálogos, FITS e documentos do Drive.

---

## 0. Onde estamos

- **Resgate de 24/08/2026** (Ana + grupo): fases 1–3, tracker em Excel com **126 comentários** consolidados (46 Rogério, 24 Shravya, 17 Ulli, 13 Thaísa, 6 Andressa, 6 Miriani, 6 Gabriel H.-Roier, 8 internos). **20 resolvidos, 102 não iniciados, 30 P0.**
- **Decisões já tomadas no resgate**
  - `main.tex` é o manuscrito canônico; `main_2.tex` é só arquivo de referência (aproveitar a redação da seleção da amostra).
  - Núcleo do artigo: **171 galáxias com espectro DESI**, texto enquadrado como exploratório.
  - ML (VAE, 2603 galáxias) e apêndice de rádio **saíram do texto principal**.
  - Existe uma reescrita da Fase 3 (`PHASE3_main_2026-08-24.tex`).
- **Os `.tex` enviados (main / main_2) são o estado antigo**: o resumo ainda afirma efeitos de ambiente e inclui ML e rádio.
- **Resultados após auditoria (N=171, R-band)**
  - Ambiente: nada sobrevive à correção de Benjamini-Hochberg (cluster vs. campo: $n_{2D}$ q≈0,12; $S_3$ q≈0,14).
  - Perturbação: **$A_1$, $\log n_{2D}$, $S_1$, $\sigma_\psi$ são robustos** (inclusive ajustando por massa e ambiente); $S_3$ é fraco; $C_1$ não se sustenta após ajuste.
  - SFR/sSFR: **provisório** (6 dos 70 p-valores da Tabela 1 não reproduzem, todos de SFR).
  - Filamentos: SCONCE com largura de banda ~19 Mpc não resolve os raios de 1 e 2,5 Mpc; rótulos inconsistentes (1/8 `fila_int`, 3/10 `fila_ext`). **Conclusões sobre filamentos não são sustentáveis hoje.**
  - Fração de perturbadas: 76% (clusters), 56% (filamentos), 60% (campo); teste global p=0,076.

---

## 1. Novidade: fluxo da amostra 213 → 171 reconstruído

Usando `galaxias_HSC_DESI.csv` (213 linhas) contra `galaxies_env_DESI_updated.fits` (171) por posição (< 1″):

| Etapa | N |
|---|---|
| Linhas na tabela antiga (espectros DESI com ID visual `AZ…`) | 213 |
| Menos linhas fora do ELAIS-N1 (COSMOS 19, XMM-LSS 4) | 190 |
| Menos 1 objeto ELAIS-N1 com z=0,2299 (AZ141), abaixo do mínimo da amostra final (z=0,2343) | 189 |
| Menos 18 espectros duplicados do mesmo objeto (mais de um `ID_DESI` por posição) | **171** |

- `Ha-emitters_HSC_DESI_DR1` (FITS, 171 linhas, 191 colunas): 171 `targetid` únicos, todos `spectype = GALAXY`. É o join pré-ambiente.
- `galaxy_coords.txt`: 171 coordenadas, todas batem com o catálogo final (< 0,41″).
- A tabela de seis bandas `mfmtk-HSC-DESI-DR1.fits` tem **151** objetos. O CSV `mfmtk-HSC-ELAIS-N1` cobre 194 IDs visuais (170 do ELAIS-N1), e 20 dos 190 IDs do ELAIS-N1 não estão nele (**provável origem do 151; confirmar**).
- **Pendente:** confirmar a regra do corte em z (provavelmente a janela do NB816, ~0,23–0,26) e a regra de escolha entre espectros duplicados.
- **Bônus:** os 22 pares de duplicatas (mesmo objeto, IDs visuais diferentes) dão uma estimativa da reprodutibilidade da classificação visual: concordância de `jc` em 17/22 (77%), de `merg` em 19/22 (86%) e da flag "perturbada" em 18/22 (82%). Calcular Cohen's κ e discutir. (Não sabemos se foram classificados de forma independente; confirmar com quem rodou o Zooniverse.)

---

## 2. Decisões que precisam da Ana e dos coautores (Fase 0)

- [ ] Confirmar a **Fase 3 como base** do texto (em vez do `main.tex` antigo).
- [ ] Confirmar o **escopo = 171 galáxias**, enquadramento exploratório.
- [ ] Confirmar **ML fora** (só volta se alguém recuperar o modelo/código) e **rádio fora** (artigo à parte da Shravya/Andressa?).
- [ ] **Filamentos:** (a) refazer com traçadores melhores e largura de banda menor, ou (b) tratar como "proximidade do ridge" exploratório / fundir em "cluster vs. não-cluster". Recomendação: (b).
- [ ] Ordem dos autores, nome/ORCID/afiliação do Gabriel H.-Roier.
- [ ] Pedir a pasta completa do resgate (`phase2_science_audit_2026-08-24/` com `input_snapshots/`) e a pasta `review_evidence/` (PDFs anotados dos coautores).

---

## 3. Plano por fases

### Fase 1: Proveniência e dados (prioridade alta)

1. **Fluxo da amostra** (tabela da seção 1 + 2603 → 1016/1040): decidir entre trocar 1040 por 1016 ou achar a versão que dava 1040. Documentar os cortes em z e a regra para duplicatas.
2. **Photo-z:** viés, NMAD e fração de outliers de `photoz_best_*` contra o z espectroscópico (pedido do Ulli; P0).
3. **SFR:** dicionário de medidas (`sfr_mizuki_zfixed`, `SFR`, `SFR_ha`), qual denominador de sSFR; tentar reproduzir os 6 p-valores que falham; recalcular SFR_Hα (Kennicutt & Evans 2012 + `Av`) e comparar com `SFR_ha`.
4. **Classificação visual:** exportar do Zooniverse (se o projeto ainda existe) votos, regra de consenso e acordo entre classificadores. Se não, descrever honestamente que só temos rótulos finais (`jc`, `merg`).
5. **Morfometryka:** decidir a base da Tabela 1: R-band N=171 vs. seis bandas N=151. Documentar os parâmetros usados.

### Fase 2: Ambiente

1. Reescrever a regra como **árvore de decisão ordenada** (interior/periferia de cluster, interior/periferia de filamento, campo, não classificado) e testar contra `R_proj`, `delta_v`, `R200_cluster`, `sigma_cluster`, `fila_dist`. Explicar os 9 não classificados e o critério de centro dos clusters.
2. Resolver o destino dos filamentos (ver Fase 0).
3. Adicionar **variáveis contínuas** (R_proj/R200, Δv) e, se viável, densidade local (pedido do Ulli).
4. Refazer a Figura 6 (mapa de ambiente) a partir dos scripts `regenerate_environment_map*.py`.

### Fase 3: Estatística e morfologia

1. Reusar `statistical_robustness_phase2_2026-08-24.py` (testado: reproduz **64/70** p-valores). Base das Tabelas 1 e 2 e do N=171 vs. N=151.
2. Trocar o AD do SciPy (que trunca em 0,001 e 0,25) por uma versão com **permutação**. Responde à dúvida do Rogério sobre amostras pequenas. Reportar tamanhos de efeito e IC.
3. **Reescrever a análise controlada da Fase 3** (o `.md` existe, o script não): IC de Wilson, χ² 3×2, regressão logística ajustada por massa e ambiente, regressão de ranks.
4. Descrever $A_1$, $S_1$, $S_3$, $C_1$, $\sigma_\psi$, $n_{2D}$, G, M20 e H e por que importam (pedido P1 do Rogério).
5. Regenerar BPT/WHAN a partir de `O3Hb`, `N2Ha` e `ew_Ha`.

### Fase 4: Figuras e texto

1. Figuras novas a partir do catálogo mestre (histogramas, correlações, dispersões, S3×n2D×SFR). Seguir `PHASE3_FIGURE_REDESIGN_BRIEF`: paleta única, rótulos em inglês, N nas legendas.
2. Reescrever Methods (maior parte dos comentários do Rogério), Discussion (limitações, caso científico para o PFS) e Conclusions.
3. Tratar os comentários em vermelho e `\rmo{}`/`\ACS{}` do `.tex`, mencionar o apêndice, citar Zooniverse, arrumar `.bib` (`cleanup_build_sources_PHASE2`).
4. Revisão final dos coautores e submissão.

---

## 4. Código disponível no Drive (`09_Code`)

| Script | Para que serve | Observação |
|---|---|---|
| `statistical_robustness_phase2_…py` | AD, Mann-Whitney, Cliff's δ, bootstrap, BH, N171 vs. N151 | Roda com `master_catalog_171_science.csv` + `full_sample_Ha_emitters-mfmtk-R.csv` |
| `audit_phase2_…py` | Catálogo mestre, fluxo da amostra, dicionário de dados | Lê `input_snapshots/` (agora temos 4 dos arquivos) |
| `regenerate_environment_map.py` / `_4slice.py` | Figura 6 e auditoria de resolução | Só plota rótulos congelados; usa cache SDSS DR16 |
| `cleanup_build_sources_PHASE2_…py` | Limpeza do `.bib` e do `.tex` | |
| `plot_morfometric_parameters.py` | PairGrid exploratório (seis bandas) | Único código que parece ser seu; não gera figura do artigo |

**Não existe código para:** atribuição de ambiente, SCONCE, SFR, Morfometryka, Zooniverse, VAE, BPT/WHAN, análise controlada da Fase 3 e figuras de histograma/correlação/dispersão.

---

## 5. Para procurar em casa (anotações / arquivos antigos)

- Scripts ou notebooks de atribuição de ambiente e configuração do SCONCE.
- Origem do catálogo de clusters (SWIRE/WHL) e critério de centro.
- Export do Zooniverse e regra de agregação dos rótulos.
- Planilha ou código de SFR_SED / SFR_Hα (colunas, calibração, correção de atenuação).
- Código/modelo do VAE (se quiser reincluir).
- Critérios de corte em z e de escolha entre espectros duplicados.

---

## 6. Ordem sugerida

Fase 0 → Fase 1 (itens 1, 4 e 3 primeiro) → Fase 2 em paralelo com Fase 3 → Fase 4.
O item mais urgente é a classificação visual (Zooniverse), porque depende de algo que pode já ter sumido.
