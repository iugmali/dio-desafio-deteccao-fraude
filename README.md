# dio-desafio-deteccao-fraude

Desafio em Python onde são usadas ferramentas para analisar dados de uma fonte para criar uma ferramenta de detecção de fraudes.

- **Notebook:** [`dio_desafio_deteccao_fraude.ipynb`](dio_desafio_deteccao_fraude.ipynb)
- **Fonte dos dados:** https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

## Etapas de análise de dados e modelagem

### 1. Instalação e importação das bibliotecas
Instalação via `pip` das bibliotecas utilizadas ao longo do projeto e importação inicial de `numpy` e `pandas`:
- `numpy` e `pandas` — manipulação e análise de dados
- `scikit-learn` — pré-processamento, divisão de dados, modelos, pipelines, métricas e ajuste de hiperparâmetros
- `matplotlib` — visualização de gráficos e curvas de avaliação
- `imblearn` (`imbalanced-learn`) — balanceamento de classes com SMOTE
- `xgboost` — modelo de *gradient boosting*
- `shap` — interpretabilidade dos modelos

### 2. Importação dos dados
Os dados são carregados diretamente da URL pública para um `DataFrame` do pandas usando `pd.read_csv(url)`.

### 3. Inspeção inicial da estrutura dos dados
Verificação da estrutura do conjunto de dados com `df.info()`:
- **284.807 registros** (sem valores nulos em nenhuma coluna)
- **31 colunas originais** (`Time`, `V1` a `V28`, `Amount` e `Class`), chegando a **33 colunas** após a etapa de *Feature Engineering* (`32 float64` e `1 int64`, ocupando aproximadamente `71,7 MB`)

### 4. Verificação do balanceamento da variável alvo (`Class`)
Análise da proporção entre transações legítimas (`0`) e fraudulentas (`1`) com `df['Class'].value_counts(normalize=True)`:
- **Classe `0` (legítima):** `0,998273` (~99,83%)
- **Classe `1` (fraude):** `0,001727` (~0,17%)

Esse forte desbalanceamento orienta a escolha de métricas (além da acurácia), pesos de classe, ajuste de limiar e técnicas de reamostragem nas etapas seguintes.

### 5. Engenharia de atributos (*Feature Engineering*)
Criação de duas novas colunas derivadas de `Amount`:
- `Amount_log`: transformação logarítmica com `np.log1p(df['Amount'])` para suavizar a assimetria da distribuição dos valores.
- `Amount_scaled`: padronização (média 0 e desvio padrão 1) com `StandardScaler().fit_transform(df[['Amount']])`.

### 6. Separação dos dados em treino e teste
Definição de `X = df.drop('Class', axis=1)` e `y = df['Class']`, seguida da divisão estratificada (`train_test_split`) mantendo a proporção das classes:
- **Treino:** 70% dos dados
- **Teste:** 30% dos dados (**85.443 amostras**: 85.295 legítimas e 148 fraudes)
- Parâmetros: `test_size=0.3`, `random_state=42`, `stratify=y`

### 7. Modelagem e avaliação com os dados desbalanceados

#### 7.1 Regressão Logística (`LogisticRegression`)
- Treinamento de `LogisticRegression(max_iter=1000)` (gerou `ConvergenceWarning` do solver `lbfgs`, pois nem todas as variáveis estavam escalonadas).
- Avaliação com `classification_report` (Classe `1` — fraude: **precision `0.86`**, **recall `0.68`**, **f1-score `0.76`**).
- Geração da **curva ROC** e cálculo do **`ROC AUC Score`: `0.9306`** (`0.9306350139341523`).
- Geração da **curva Precision-Recall** (`precision_recall_curve`).
- **Ajuste de limiar de decisão** (*threshold tuning*): usando as probabilidades `y_probs` da Regressão Logística com `threshold = 0.3` (em vez do padrão `0.5`), o recall de fraude subiu de `0.68` para `0.71`, enquanto a precision caiu de `0.86` para `0.82` (f1-score mantido em `0.76`).

#### 7.2 Random Forest (`RandomForestClassifier`)
- Treinamento com `n_estimators=50`, `max_depth=10`, `class_weight='balanced'`, `n_jobs=1`, `random_state=42`.
- Avaliação com `classification_report` (Classe `1`: **precision `0.74`**, **recall `0.80`**, **f1-score `0.77`**).
- Reexecução dentro de um **`Pipeline`** com `StandardScaler` + `RandomForestClassifier` (mesmos hiperparâmetros), obtendo os mesmos resultados — esperado, pois modelos baseados em árvores são invariantes à escala.

#### 7.3 XGBoost (`XGBClassifier`), ajuste de hiperparâmetros e SHAP
- Treinamento com `scale_pos_weight=10` e `eval_metric='logloss'`.
- Avaliação com `classification_report` (Classe `1`: **precision `0.89`**, **recall `0.79`**, **f1-score `0.84`** — melhor equilíbrio no cenário desbalanceado).
- **Importância das features:** gráfico de barras com `xgb.feature_importances_`, destacando principalmente as variáveis de índice `14` (`V14`), `10` (`V10`), `17` (`V17`), `12` (`V12`) e `4` (`V4`).
- **Busca em grade (`GridSearchCV`):** avaliação de `n_estimators` (`[50, 100]`) e `max_depth` (`[3, 5]`) com validação cruzada `cv=3` e métrica `scoring='recall'` em `XGBClassifier(eval_metric="logloss")`. Melhores parâmetros encontrados: `{'max_depth': 5, 'n_estimators': 50}`.
- **Interpretabilidade com SHAP:** cálculo dos valores SHAP (`shap.Explainer(xgb)`) para `X_test[:100]` e visualização em gráfico de barras (`shap.plots.bar`). As variáveis de maior impacto médio absoluto foram `V14` (`+1.95`), `V4` (`+1.62`), `V10` (`+0.53`), `Time` (`+0.44`) e `V12` (`+0.43`).

### 8. Balanceamento de dados e nova divisão treino/teste
Foram aplicadas duas estratégias para equilibrar as classes (50% legítimas / 50% fraudes):
- **Undersampling aleatório:** seleção de todas as transações fraudulentas (`Class == 1`) e de uma amostra aleatória do mesmo tamanho de transações legítimas (`Class == 0`, `random_state=42`), gerando `X_under` e `y_under` (proporção confirmada de `0.5` / `0.5`).
- **Oversampling com SMOTE:** geração sintética de exemplos da classe minoritária sobre `(X, y)` com `SMOTE(random_state=42)`, produzindo `X_res` e `y_res`.

Em seguida, ambos os conjuntos balanceados foram divididos em treino e teste (`test_size=0.3`, `random_state=42`, `stratify=...`):
- **SMOTE (`X_test_over`):** 170.589 amostras (85.295 legítimas e 85.294 fraudes)
- **Undersampling (`X_test_under`):** 296 amostras (148 legítimas e 148 fraudes)

### 9. Modelagem e interpretabilidade com os dados balanceados

#### 9.1 Pipeline com Random Forest
O mesmo `Pipeline` (`StandardScaler` + `RandomForestClassifier` com `n_estimators=50`, `max_depth=10`, `class_weight='balanced'`, `random_state=42`) foi treinado e avaliado nos dois cenários:
- **SMOTE:** acurácia `0.99`; `Fraud` com precision `1.00`, recall `0.98`, f1-score `0.99` (`Legit`: precision `0.98`, recall `1.00`, f1-score `0.99`).
- **Undersampling:** acurácia `0.94`; `Fraud` com precision `0.96`, recall `0.92`, f1-score `0.94` (`Legit`: precision `0.92`, recall `0.96`, f1-score `0.94`).

#### 9.2 XGBoost
`XGBClassifier(scale_pos_weight=10, eval_metric='logloss')` foi treinado e avaliado nos dois cenários:
- **SMOTE:** acurácia `1.00`; precision, recall e f1-score de `1.00` em ambas as classes.
- **Undersampling:** acurácia `0.94`; precision, recall e f1-score de `0.94` em ambas as classes.

#### 9.3 Interpretabilidade com SHAP
Nova execução de `shap.Explainer(xgb)` com `shap.plots.bar` sobre `X_test_over[:100]`, destacando `V14` (`+2.52`), `V4` (`+1.63`), `V10` (`+1.22`), `V12` (`+0.85`) e `V17` (`+0.71`).

## Resumo comparativo (Classe `1` — Fraude)

| Modelo / Cenário | Precision | Recall | F1-score | Amostras de teste (Fraude) |
| --- | :---: | :---: | :---: | :---: |
| Logistic Regression (threshold `0.5`) | 0.86 | 0.68 | 0.76 | 148 |
| Logistic Regression (threshold `0.3`) | 0.82 | 0.71 | 0.76 | 148 |
| Random Forest (`class_weight='balanced'`) | 0.74 | 0.80 | 0.77 | 148 |
| Pipeline: Scaler + Random Forest | 0.74 | 0.80 | 0.77 | 148 |
| XGBoost (`scale_pos_weight=10`) | 0.89 | 0.79 | 0.84 | 148 |
| Pipeline: Scaler + Random Forest (SMOTE) | 1.00 | 0.98 | 0.99 | 85.294 |
| Pipeline: Scaler + Random Forest (Undersampling) | 0.96 | 0.92 | 0.94 | 148 |
| XGBoost (SMOTE) | 1.00 | 1.00 | 1.00 | 85.294 |
| XGBoost (Undersampling) | 0.94 | 0.94 | 0.94 | 148 |

## Observações técnicas sobre o notebook
- **Ordem de execução de `df.info()`:** a célula foi executada após a criação de `Amount_log` e `Amount_scaled`, por isso exibe 33 colunas em vez das 31 originais.
- **Possível vazamento de dados (*data leakage*):** tanto `StandardScaler` (em `Amount`) quanto `SMOTE` foram ajustados sobre o conjunto completo antes do `train_test_split`. No caso do SMOTE, isso pode superestimar as métricas do conjunto de teste (valores de `0.99`–`1.00`), pois amostras sintéticas geradas a partir de vizinhos próximos podem aparecer tanto no treino quanto no teste.
- **Convergência na Regressão Logística:** o modelo foi treinado com colunas em escalas muito distintas (como `Time` e `Amount` original junto de `Amount_scaled`), gerando `ConvergenceWarning`.
- **Célula de ajuste de limiar:** está posicionada abaixo da seção de Random Forest, mas avalia `y_probs`, que veio do modelo `LogisticRegression`.
- **Resultados do `GridSearchCV`:** os melhores hiperparâmetros (`max_depth=5`, `n_estimators=50`) foram exibidos, mas não foram reaplicados no modelo `xgb` subsequente (e o grid não incluiu `scale_pos_weight`).
- **SHAP final:** como a célula anterior ajustou `xgb` por último nos dados de *undersampling*, o explainer final explica esse modelo aplicado a `X_test_over[:100]`.
- **Redundância de `Amount`:** `Amount`, `Amount_log` e `Amount_scaled` foram mantidas simultaneamente em `X`.


