import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import ks_2samp
import matplotlib.pyplot as plt
import numpy as np

# --- 1. CARREGAR E PREPARAR DADOS ---
try:
    df = pd.read_csv(r"C:\Users\luvss\Downloads\Case\Modelo_Credito\dados_credito_sinteticos.csv")
except FileNotFoundError:
    print("❌ Rode o gerador_dados.py primeiro!")
    exit()

X = df[['idade', 'renda_mensal', 'divida_total', 'score_bureau']]
y = df['inadimplente']

# Divisão Treino/Teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# --- 2. TREINAR LIGHTGBM ---
print("🚀 Treinando Modelo...")
clf = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42, verbose=-1)
clf.fit(X_train, y_train)

# Probabilidade de ser Mau Pagador (Default)
y_prob = clf.predict_proba(X_test)[:, 1]

# Criamos um DataFrame de Resultados para facilitar a análise
df_result = X_test.copy()
df_result['target_real'] = y_test
df_result['prob_modelo_novo'] = y_prob
# Vamos assumir que o 'score_bureau' (que vai de 0 a 1000) é o modelo antigo/benchmark
df_result['score_legado'] = df_result['score_bureau'] 

# ==============================================================================
# 📊 ANÁLISE 1: KS (KOLMOGOROV-SMIRNOV)
# ==============================================================================
print("\n" + "="*40)
print("📊 RESULTADOS DE PERFORMANCE (KS & GINI)")
print("="*40)

# Cálculo do Gini
auc = roc_auc_score(y_test, y_prob)
gini = (2 * auc) - 1

# Cálculo do KS
# Separa as probabilidades dos Bons (0) e dos Maus (1)
prob_bons = df_result[df_result['target_real'] == 0]['prob_modelo_novo']
prob_maus = df_result[df_result['target_real'] == 1]['prob_modelo_novo']

ks_statistic, p_value = ks_2samp(prob_maus, prob_bons)

print(f"✅ KS (Separação): {ks_statistic:.2%} (Ideal > 30%)")
print(f"✅ Gini: {gini:.2%} (Ideal > 40%)")
print(f"✅ AUC:  {auc:.4f}")

# Gráfico do KS Visual
plt.figure(figsize=(10, 5))

# Plotando as distribuições acumuladas
plt.hist(prob_bons, bins=100, density=True, cumulative=True, histtype='step', label='Bons (Acumulado)', color='green')
plt.hist(prob_maus, bins=100, density=True, cumulative=True, histtype='step', label='Maus (Acumulado)', color='red')
plt.title(f'Curva KS (Max Separação: {ks_statistic:.2%})')
plt.xlabel('Probabilidade de Default')
plt.ylabel('População Acumulada')
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# ==============================================================================
# 🔄 ANÁLISE 2: SWAP SET (MATRIZ DE TROCA) 
# ==============================================================================
print("\n" + "="*40)
print("🔄 SWAP ANALYSIS (IMPACTO NA APROVAÇÃO)")
print("="*40)

# 1. Definir Pontos de Corte
corte_legado = 400 
df_result['decisao_legado'] = df_result['score_legado'].apply(lambda x: 'Aprovado' if x > corte_legado else 'Reprovado')

corte_novo = 0.20
df_result['decisao_novo'] = df_result['prob_modelo_novo'].apply(lambda x: 'Aprovado' if x < corte_novo else 'Reprovado')

# 2. Criar a Matriz de Swap
swap_matrix = pd.crosstab(
    df_result['decisao_legado'], 
    df_result['decisao_novo']
)

# --- CORREÇÃO AQUI: Forçamos as colunas/linhas a existirem ---
categories = ['Aprovado', 'Reprovado']
swap_matrix = swap_matrix.reindex(index=categories, columns=categories, fill_value=0)

print(f"Corte Legado (Score > {corte_legado}) vs Corte Novo (PD < {corte_novo:.0%})")
print("-" * 60)
print(swap_matrix)
print("-" * 60)

# 3. Interpretação Segura (Agora não vai dar erro de chave)
mantidos = swap_matrix.loc['Aprovado', 'Aprovado']
troca_positiva = swap_matrix.loc['Reprovado', 'Aprovado'] # Clientes ganhos
troca_negativa = swap_matrix.loc['Aprovado', 'Reprovado'] # Clientes perdidos
total_analisado = swap_matrix.values.sum()

print(f"\n📝 RESUMO EXECUTIVO ({total_analisado} clientes no teste):")
print(f"1. MANTIDOS: {mantidos} clientes aprovados em ambos.")
print(f"2. GAIN (Novos Clientes): O modelo novo aprovou {troca_positiva} que o antigo recusava.")
print(f"3. LOSS (Cortados): O modelo novo barrou {troca_negativa} que o antigo aprovava.")

# Validação de Inadimplência dos ganhos
novos_clientes = df_result[(df_result['decisao_legado'] == 'Reprovado') & (df_result['decisao_novo'] == 'Aprovado')]
if len(novos_clientes) > 0:
    bad_rate_novos = novos_clientes['target_real'].mean()
    print(f"--> Inadimplência real dos clientes ganhos: {bad_rate_novos:.1%}")
else:
    print("--> Nenhum cliente novo foi capturado nesta rodada.")