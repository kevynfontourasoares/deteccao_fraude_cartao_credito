# deteccao_fraude_cartao_credito
# Detecção de Anomalias em Transações com Cartão de Crédito

Projeto desenvolvido no Google Colab para identificar transações fraudulentas em uma base de dados real e altamente desbalanceada utilizando Python e bibliotecas de Machine Learning.

## 1. O problema e o impacto do desbalanceamento
A base de dados possui cerca de **99,83% de transações legítimas** e apenas **0,17% de fraudes**. Em um cenário assim, a **acurácia** engana: um modelo que chutasse "transação normal" em tudo já acertaria mais de 99,8% das vezes, mas deixaria passar 100% das fraudes.

Por isso, o foco da avaliação foi a **classe de fraude (1)**, acompanhando **recall** (quantas fraudes reais conseguimos pegar), **precision** (quando o modelo aponta fraude, quantas vezes ele acerta), **F1-score**, **curva ROC** e, principalmente, a **curva Precision-Recall** (mais indicada para bases desbalanceadas).

## 2. Preparação dos dados
- Carregamento do dataset diretamente via URL com `pandas` (sem subir o arquivo pesado para o repositório).
- Exploração inicial da proporção das classes com `value_counts(normalize=True)`.
- Criação de transformação logarítmica (`np.log1p`) para o valor da transação e padronização com `StandardScaler`.
- Separação em treino e teste utilizando `stratify` para manter a mesma proporção de fraudes nos dois conjuntos.

## 3. Comparação entre os modelos (classe de fraude)
Treinei e avaliei três abordagens principais:
- **Regressão Logística (baseline):** precision `0.86`, recall `0.62`, F1-score `0.72`.
- **Random Forest (`class_weight="balanced"`):** precision `0.83`, recall `0.76`, F1-score `0.80`.
- **XGBoost (`n_estimators=50`, `max_depth=10`):** precision `0.88`, recall `0.72`, F1-score `0.79`.

## 4. Limiar de decisão e explicabilidade com SHAP
- Ao testar o **Random Forest dentro de um `Pipeline`** e baixar o limiar de decisão de `0.5` para **`0.3`**, o **recall** subiu de `0.76` para **`0.81`** (capturando mais fraudes), enquanto a **precision** passou de `0.83` para `0.63` (gerando mais alertas para revisão). Isso mostra o *trade-off* entre aumentar a captura de fraudes e manter a precisão.
- Na análise com **SHAP** sobre o modelo XGBoost, as variáveis que mais impactaram as decisões foram **V18**, **V14** e **V4**, seguidas por **V10** e **V12**.

## 5. O que eu mudei em relação ao que a Expert fez
- Ajuste e comparação de hiperparâmetros nos modelos de árvore e busca com **`GridSearchCV`** otimizando o **`recall`** (encontrando `max_depth=5` e `n_estimators=100` no teste com XGBoost).
- Montagem de `Pipeline` com `StandardScaler` e teste do limiar `0.3` no Random Forest para elevar a taxa de detecção de fraudes.

## Como executar
O notebook completo (com as células executadas, tabelas e gráficos salvos) está disponível neste repositório em formato `.ipynb` e pode ser aberto diretamente no **Google Colab**.
