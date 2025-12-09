# 🏦 Credit Studio: End-to-End Risk Modeling

> Um laboratório completo de Modelagem de Risco de Crédito desenvolvido em Python e Streamlit. Simula o ciclo de vida real de um modelo de Credit Scoring: da geração de safras (vintages) até a estratégia de aprovação, passando pelo treinamento de Machine Learning.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-green)

## 🎯 Objetivo do Projeto

Este projeto foi desenvolvido para demonstrar a aplicação prática de conceitos avançados de **Risco de Crédito** e **Machine Learning**. Ele permite que o usuário atue como um Cientista de Dados e um Analista de Estratégia simultaneamente, controlando:

1.  **Data Generation:** Criação de dados sintéticos com comportamento temporal realista (Safras).
2.  **Modeling:** Treinamento de modelos **LightGBM** com controle total de hiperparâmetros.
3.  **Validation:** Monitoramento de estabilidade (**PSI**), performance (**KS**) e detecção de Overfitting/Data Leakage.
4.  **Strategy:** Simulação de pontos de corte (Cutoffs) e impacto na inadimplência (Bad Rate).

---

## 🛠️ Stack Tecnológica

* **Frontend/UI:** [Streamlit](https://streamlit.io/)
* **Data Manipulation:** Pandas, Numpy
* **Machine Learning:** LightGBM
* **Statistics:** Scipy (KS Test)
* **Data Viz:** Plotly Express & Graph Objects
* **Synthetic Data:** Faker

---

## 🚀 Funcionalidades Principais

### 1. Fábrica de Dados (Data Factory)
* Geração de dados volumétricos divididos por **Safras (Vintages)**.
* **Time Splitting Realista:** Separação automática entre **DES** (Desenvolvimento/Passado) e **OOT** (Out of Time/Futuro).
* **Amostragem Avançada:** Capacidade de definir safras específicas para **OOS** (Out of Sample) e **VAL** (Validação).
* **Drift Simulation:** Simula piora econômica nas safras futuras (OOT) para testar a robustez do modelo.

### 2. Treinamento Avançado (Model Training)
* Implementação do algoritmo **LightGBM**.
* **Fine-Tuning:** Interface visual para ajuste de hiperparâmetros:
    * *Basic:* Learning Rate, N Estimators, Max Depth.
    * *Advanced:* L1/L2 Regularization, Bagging Fraction, Feature Fraction.
* **Educational Mode:** Checkbox opcional para simular **Data Leakage** (treinar com a base completa) e visualizar os efeitos nocivos do overfitting.

### 3. Estratégia & Monitoramento (Strategy Dashboard)
* **KS Dinâmico:** Cálculo automático do Kolmogorov-Smirnov para cada amostra (Geral, DES, OOT, VAL).
* **Population Stability (PSI Visual):** Gráfico de estabilidade baseado em **Decis (Deciles)** calculados sobre a régua de Desenvolvimento, permitindo identificar mudanças bruscas no perfil da população.
* **KS Temporal:** Monitoramento da performance do modelo safra a safra.
* **Simulador de Aprovação:** Ferramenta interativa para definir a taxa de aprovação desejada e projetar a **Inadimplência (Bad Rate)** esperada.

---