# Análise Estatística e ML: Adaptação Multi-Tenant no call_predict

> **Data:** 2026-12-03
> **Contexto:** Conexão de novos clientes (ex.: Versa, Kravi) ao call_predict, cujos modelos atuais (xgboost_LS_model.pkl e xgboost_model_TP_V1.pkl) foram treinados majoritariamente com dados da MindFlow.

---

## 1. Diagnóstico do Estado Atual
- Os modelos atuais utilizam exclusivamente features do histórico de chamadas (Retell_calls_Mindflow) e dados derivados do telefone (ddd, Regiao, hora_contato, dia_semana, contagens de disconnection_reason, etc.).
- Os campos empresa e segmento do /webhook/predict apenas passam pelo call_predict até o pre_call_processing e **não** entram nos modelos.
- **Problema estatístico (Conditional Shift):** A distribuição condicional $P(\text{Atender} \mid \text{hora}, \text{dia}, X)$ varia entre públicos diferentes. Sem adaptação, um lead novo de outro cliente cai na curva média da MindFlow.

---

## 2. Avaliação da Feature Categórica cliente (client_id) Pura
Embora o XGBoost suporte pd.Categorical nativamente (enable_categorical=True, 	ree_method="hist"), usar apenas client_id nominal puro tem 3 limitações críticas no curto prazo:
1. **Armadilha de Volume Amostral (Poda vs. Overfitting):** Clientes novos têm poucas chamadas (ex.: Versa com ~15 chamadas vs. 3.544+ da MindFlow). Com regularização padrão (min_child_weight >= 1, gamma > 0), a árvore poda o split do cliente menor; sem regularização, decora ruído.
2. **Cold Start Semântico:** Um ID opaco ("9") não transfere aprendizado para o próximo cliente novo ("10").
3. **Viés de Seleção (*Selection Bias*):** Com EXPLORATION_RATE = 0.05 (95% exploitation), 95% das chamadas de um cliente novo serão agendadas nos horários de pico da MindFlow, censurando a coleta de dados nos demais horários.

---

## 3. Caminhos Recomendados para Implementação Futura (Mantendo 1 Modelo Global)

### A. Features de Perfil de Público (Generalização)
Substituir ou complementar client_id por features categóricas de domínio configuradas por tenant em client_configurations:
- perfil_lead: ex. 2b_decisor, 2b_operacional, 2c_condomino, 2c_varejo
- 	emperatura_origem: ex. inbound, outbound_frio, ase_ativa

Permite que a árvore compartilhe massa amostral entre clientes com públicos semelhantes desde o dia 1.

### B. *Empirical Bayes / Hierarchical Shrinkage* (Adaptação Progressiva)
Injetar como feature numérica contínua a taxa histórica suavizada do cliente naquela hora (*m-estimate smoothing*):

$$\hat{p}_{c, h} = \frac{n_{c,h} \cdot \bar{y}_{c,h} + m \cdot \bar{y}_{\text{global}, h}}{n_{c,h} + m}

- Quando $n_{c,h} \ll m$ (cliente novo), a estimativa converge para a média global ($\bar{y}_{\text{global}, h}$), evitando overfitting.
- Conforme $n_{c,h}$ cresce, a estimativa converge para a taxa real do cliente naquele horário ($\bar{y}_{c,h}$) sem exigir re-treino imediato do .pkl.

### C. *Cold-Start Exploration* + Calibração por Cliente
- **Exploração adaptativa:** Para clientes com menos de $N_{\min}$ chamadas (ex.: < 300), elevar temporariamente o exploration_rate (ex.: 30%–50% na janela comercial do cliente) para coletar dados não enviesados em todos os horários.
- **Thresholds e janelas por cliente:** Parametrizar ls_threshold, 	p_blocked_start e 	p_blocked_end por client_id.

---

## 4. Pré-requisito de Engenharia Multi-Tenant
No services.py do call_predict, a consulta a Retell_calls_Mindflow e a escrita em workflow_executions / model_executions ainda usam um SUPABASE_URL único do .env. Para operar multi-tenant (ex.: Versa em ersa-db), será necessário resolver dinamicamente as credenciais do tenant via client_configurations no Supabase Master (mesmo padrão do pre_call_processing).