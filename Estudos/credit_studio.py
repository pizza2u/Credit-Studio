import streamlit as st
import pandas as pd
import lightgbm as lgb
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import ks_2samp

# --- CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(page_title="Credit Scoring Studio", layout="wide", page_icon="🎛️")

# --- CSS PARA ESTILO (Kaggle Style) ---
st.markdown("""
<style>
    .metric-box {
        background-color: #ffffff;
        border-left: 5px solid #4e73df;
        padding: 15px;
        border-radius: 5px;
        color: #31333F;
    }
    .highlight { color: #4e73df; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

st.title("🎛️ Credit Studio: Treinamento & Política")
st.markdown("Treine modelos LightGBM e simule impactos de negócio (Swap Set) em tempo real.")

# --- 1. CARREGAMENTO DE DADOS (COM CACHE) ---
@st.cache_data
def carregar_dados():
    try:
        df = pd.read_csv("dados_credito_sinteticos.csv")
        return df
    except FileNotFoundError:
        return None

df = carregar_dados()

if df is None:
    st.error("❌ Arquivo 'dados_credito_sinteticos.csv' não encontrado. Rode o gerador primeiro!")
    st.stop()

# --- SIDEBAR: HIPERPARÂMETROS & POLÍTICA ---
st.sidebar.header("⚙️ Configuração do Modelo")
n_estimators = st.sidebar.slider("Número de Árvores (Trees)", 50, 500, 100)
learning_rate = st.sidebar.slider("Learning Rate", 0.01, 0.5, 0.05)
max_depth = st.sidebar.slider("Profundidade Máx.", 2, 10, 5)

st.sidebar.markdown("---")
st.sidebar.header("⚖️ Política de Crédito (Cortes)")
st.sidebar.markdown("Defina quem é aprovado/reprovado.")

# Sliders de Decisão
corte_score_legado = st.sidebar.slider("Corte Score Legado (Min)", 0, 1000, 400, help="Quem tiver score abaixo disso é reprovado na política antiga.")
corte_pd_novo = st.sidebar.slider("Corte PD Modelo Novo (Máx %)", 5, 100, 20, help="Quem tiver risco acima disso é reprovado no modelo novo.") / 100

# --- 2. TREINAMENTO (BOTÃO DE AÇÃO) ---
# Separar dados
X = df[['idade', 'renda_mensal', 'divida_total', 'score_bureau']]
y = df['inadimplente']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Container principal
if st.sidebar.button("🚀 Treinar Modelo Agora", type="primary"):
    with st.spinner("Treinando LightGBM..."):
        # Treino
        clf = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=42,
            verbose=-1
        )
        clf.fit(X_train, y_train)
        
        # Previsões
        y_prob = clf.predict_proba(X_test)[:, 1]
        
        # Guardar resultados no Session State para não perder ao mexer nos filtros
        st.session_state['modelo_treinado'] = True
        st.session_state['y_test'] = y_test
        st.session_state['y_prob'] = y_prob
        st.session_state['X_test'] = X_test
        st.session_state['clf'] = clf

# --- 3. EXIBIÇÃO DOS RESULTADOS ---
if 'modelo_treinado' in st.session_state:
    y_test = st.session_state['y_test']
    y_prob = st.session_state['y_prob']
    X_test = st.session_state['X_test']
    clf = st.session_state['clf']

    # --- CÁLCULO DE MÉTRICAS ---
    auc = roc_auc_score(y_test, y_prob)
    gini = (2 * auc) - 1
    
    # KS Calculation
    df_metrics = pd.DataFrame({'target': y_test, 'prob': y_prob})
    prob_bons = df_metrics[df_metrics['target'] == 0]['prob']
    prob_maus = df_metrics[df_metrics['target'] == 1]['prob']
    ks_stat, _ = ks_2samp(prob_maus, prob_bons)

    # KPI Cards
    c1, c2, c3 = st.columns(3)
    c1.metric("🏆 KS (Separação)", f"{ks_stat:.2%}", delta="Quanto maior melhor")
    c2.metric("📈 Gini", f"{gini:.2%}", delta="Performance de Banco")
    c3.metric("🎯 AUC", f"{auc:.4f}")

    # --- ABAS DE ANÁLISE ---
    tab1, tab2 = st.tabs(["📊 Gráficos Técnicos", "🔄 Swap Set & Impacto"])

    with tab1:
        col_g1, col_g2 = st.columns(2)
        
        # Gráfico ROC
        with col_g1:
            st.subheader("Curva ROC")
            fig_roc, ax = plt.subplots()
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            ax.plot(fpr, tpr, color='blue', label=f'AUC = {auc:.2f}')
            ax.plot([0, 1], [0, 1], 'k--')
            ax.set_xlabel('Falsos Positivos')
            ax.set_ylabel('Verdadeiros Positivos')
            ax.legend()
            st.pyplot(fig_roc)

        # Gráfico Feature Importance
        with col_g2:
            st.subheader("Importância das Variáveis")
            fig_imp, ax = plt.subplots()
            lgb.plot_importance(clf, ax=ax, importance_type='gain', max_num_features=10, height=0.5, color='#4e73df')
            st.pyplot(fig_imp)
        
        # Gráfico KS
        st.subheader("Curva KS (Densidade)")
        fig_ks, ax = plt.subplots(figsize=(10, 3))
        ax.hist(prob_bons, bins=100, density=True, cumulative=True, histtype='step', label='Bons', color='green', linewidth=2)
        ax.hist(prob_maus, bins=100, density=True, cumulative=True, histtype='step', label='Maus', color='red', linewidth=2)
        ax.set_title(f"KS = {ks_stat:.2%}")
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig_ks)

    with tab2:
        st.subheader("Simulação de Política de Crédito")
        st.info("Ajuste os 'Cortes' na barra lateral para ver o impacto nesta matriz em tempo real.")

        # Preparar dados para Swap
        df_swap = X_test.copy()
        df_swap['target_real'] = y_test
        df_swap['prob_novo'] = y_prob
        df_swap['score_legado'] = df_swap['score_bureau'] # Simulando que a variável bureau é o modelo antigo

        # Aplicar Cortes (Dinâmicos via Sidebar)
        df_swap['decisao_legado'] = df_swap['score_legado'].apply(lambda x: 'Aprovado' if x > corte_score_legado else 'Reprovado')
        df_swap['decisao_novo'] = df_swap['prob_novo'].apply(lambda x: 'Aprovado' if x < corte_pd_novo else 'Reprovado')

        # Criar Matriz Robusta
        swap_matrix = pd.crosstab(df_swap['decisao_legado'], df_swap['decisao_novo'])
        categories = ['Aprovado', 'Reprovado']
        swap_matrix = swap_matrix.reindex(index=categories, columns=categories, fill_value=0)

        # Visualizar Matriz
        col_tbl, col_kpi = st.columns([1, 1])
        
        with col_tbl:
            st.write("**Matriz de Troca (Swap Matrix)**")
            st.dataframe(swap_matrix.style.background_gradient(cmap='Blues'), use_container_width=True)

        with col_kpi:
            ganhos = swap_matrix.loc['Reprovado', 'Aprovado']
            perdas = swap_matrix.loc['Aprovado', 'Reprovado']
            mantidos = swap_matrix.loc['Aprovado', 'Aprovado']
            
            st.markdown(f"""
            <div class="metric-box">
                <h4>Impacto no Negócio</h4>
                <ul>
                    <li>✅ <b>Novos Clientes (Gain):</b> {ganhos} (Eram recusados, agora aceitos)</li>
                    <li>🛡️ <b>Risco Evitado (Loss):</b> {perdas} (Eram aceitos, agora recusados)</li>
                    <li>🤝 <b>Carteira Mantida:</b> {mantidos}</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            # Análise de Qualidade dos Ganhos
            novos = df_swap[(df_swap['decisao_legado']=='Reprovado') & (df_swap['decisao_novo']=='Aprovado')]
            bad_rate = novos['target_real'].mean() if len(novos) > 0 else 0
            
            st.metric("Inadimplência dos Novos Clientes", f"{bad_rate:.1%}", 
                     delta="-Bom" if bad_rate < 0.10 else "+Cuidado", delta_color="inverse")

else:
    st.info("👈 Ajuste os parâmetros na barra lateral e clique em 'Treinar Modelo' para começar.")