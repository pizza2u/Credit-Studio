import streamlit as st
import pandas as pd
import numpy as np
import lightgbm as lgb
from faker import Faker
from scipy.stats import ks_2samp
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# --- CONFIGURAÇÃO INICIAL ---
st.set_page_config(page_title="Credit Model Studio Pro", layout="wide", page_icon="🏦")
fake = Faker('pt_BR')

# CSS para cards de métricas
st.markdown("""
<style>
    .metric-card { background-color: #f0f2f6; border-left: 5px solid #4e73df; padding: 15px; border-radius: 5px; color: black; }
    .kpi-number { font-size: 24px; font-weight: bold; color: #4e73df; }
</style>
""", unsafe_allow_html=True)

st.title("🏦 Credit Model Studio: Do Zero ao OOT")
st.markdown("Fluxo completo: **Geração de Safras** -> **Treino (LightGBM)** -> **Monitoramento (KS/OOT)**")

# Criando as 3 Abas Principais
tab_data, tab_model, tab_strategy = st.tabs(["1. Fábrica de Dados (Safras)", "2. Treinamento do Modelo", "3. Estratégia & Monitoramento"])

# ==============================================================================
# ABA 1: FÁBRICA DE DADOS (GERAÇÃO)
# ==============================================================================
with tab_data:
    st.header("🏭 Geração de Dados com Estrutura de Safra")
    
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        data_inicio = st.date_input("Início", datetime(2023, 1, 1))
        vol_safra = st.number_input("Clientes por Safra", 500, 5000, 1000)
    with col_d2:
        data_fim = st.date_input("Fim", datetime(2023, 12, 1))
        bad_rate_target = st.slider("Bad Rate Alvo (%)", 5, 50, 15) / 100

    # Configuração de Amostras
    st.subheader("Definição de Amostras (Splitting)")
    safras_geradas = pd.date_range(start=data_inicio, end=data_fim, freq='MS').strftime("%Y-%m").tolist()
    
    corte_oot = st.selectbox("Qual safra inicia o OOT (Out of Time)?", safras_geradas, index=int(len(safras_geradas)*0.7))
    safras_oos = st.multiselect("Safras OOS (Out of Sample - Exceção)", safras_geradas)

    def gerar_safra_realista(safra, n, br_target):
        # Seed baseada na safra para reprodutibilidade
        np.random.seed(int(safra.replace("-", "")))
        
        dados = {
            'safra': [safra] * n,
            'idade': np.random.randint(18, 80, n),
            'renda': np.random.lognormal(8.0, 0.6, n).round(2),
        }
        
        # Feature Engineering Sintética
        dados['divida'] = (dados['renda'] * np.random.uniform(0.1, 12.0, n)).round(2)
        dados['score_bureau'] = np.clip(900 - (dados['divida']/dados['renda']*20) + np.random.normal(0, 50, n), 0, 1000).astype(int)
        
        # Target (com leve drift temporal simulado)
        drift = 0
        if safra >= corte_oot: drift = 0.2 # Simula piora no OOT
        
        prob_real = 1 / (1 + np.exp((dados['score_bureau'] - 400)/100 - drift))
        prob_real *= (br_target / prob_real.mean()) # Ajuste de taxa
        dados['mau_pagador'] = np.random.binomial(1, np.clip(prob_real, 0, 1))
        
        return pd.DataFrame(dados)

    if st.button("🚀 Gerar Base de Dados", type="primary"):
        dfs = []
        for s in safras_geradas:
            df_temp = gerar_safra_realista(s, vol_safra, bad_rate_target)
            
            # Etiquetagem
            if s in safras_oos: df_temp['amostra'] = '3. OOS'
            elif s < corte_oot: df_temp['amostra'] = '1. DES'
            else: df_temp['amostra'] = '2. OOT'
            
            dfs.append(df_temp)
            
        st.session_state['df_full'] = pd.concat(dfs, ignore_index=True)
        st.success(f"Base gerada: {len(st.session_state['df_full'])} linhas. Vá para a Aba 2!")
        
    # Preview
    if 'df_full' in st.session_state:
        st.dataframe(st.session_state['df_full'].head(5), use_container_width=True)
        # Gráfico de Bad Rate por Safra
        df_agrup = st.session_state['df_full'].groupby(['safra', 'amostra'])['mau_pagador'].mean().reset_index()
        fig_br = px.bar(df_agrup, x='safra', y='mau_pagador', color='amostra', title="Bad Rate por Safra (Dados Históricos)")
        st.plotly_chart(fig_br, use_container_width=True)

# ==============================================================================
# ABA 2: TREINAMENTO (MODELAGEM)
# ==============================================================================
with tab_model:
    st.header("🧠 Treinamento do Modelo (Machine Learning)")
    
    if 'df_full' not in st.session_state:
        st.warning("⚠️ Gere os dados na Aba 1 primeiro.")
    else:
        df = st.session_state['df_full']
        
        col_t1, col_t2 = st.columns([1, 2])
        
        with col_t1:
            st.subheader("Hiperparâmetros")
            n_estimators = st.slider("Nº Árvores", 50, 500, 100)
            lr = st.slider("Learning Rate", 0.01, 0.3, 0.05)
            max_depth = st.slider("Profundidade", 2, 8, 3)
            
            features = ['idade', 'renda', 'divida', 'score_bureau']
            target = 'mau_pagador'
            
            treinar_btn = st.button("Treinar LightGBM Agora")

        with col_t2:
            if treinar_btn:
                with st.spinner("Filtrando base DES e treinando..."):
                    # 1. Separar APENAS a base de Desenvolvimento
                    df_train = df[df['amostra'] == '1. DES']
                    X_train = df_train[features]
                    y_train = df_train[target]
                    
                    # 2. Treinar
                    clf = lgb.LGBMClassifier(n_estimators=n_estimators, learning_rate=lr, max_depth=max_depth, verbose=-1, random_state=42)
                    clf.fit(X_train, y_train)
                    
                    # 3. Aplicar Scoring na BASE INTEIRA (DES + OOT + OOS)
                    # Aqui criamos a probabilidade que será usada no KS
                    probs = clf.predict_proba(df[features])[:, 1]
                    df['prob_modelo'] = probs
                    
                    # Salvar no Session State
                    st.session_state['df_scored'] = df
                    st.session_state['modelo'] = clf
                    st.success("Modelo Treinado e Base Pontuada! Siga para a Aba 3.")
            
            # Mostra Feature Importance se modelo existir
            if 'modelo' in st.session_state:
                st.subheader("Importância das Variáveis")
                clf_loaded = st.session_state['modelo']
                imp_df = pd.DataFrame({'Feature': features, 'Gain': clf_loaded.feature_importances_}).sort_values('Gain', ascending=True)
                fig_imp = px.bar(imp_df, x='Gain', y='Feature', orientation='h', title="O que o modelo aprendeu?")
                st.plotly_chart(fig_imp, use_container_width=True)

# ==============================================================================
# ABA 3: ESTRATÉGIA E MONITORAMENTO (KS E SWAP)
# ==============================================================================
with tab_strategy:
    st.header("📈 Monitoramento e Estratégia")
    
    if 'df_scored' not in st.session_state:
        st.info("⚠️ Treine o modelo na Aba 2 para habilitar esta visão.")
    else:
        df_scored = st.session_state['df_scored']
        safras_lista = sorted(df_scored['safra'].unique())
        
        # --- 3.1 GRÁFICO DE KS POR SAFRA ---
        st.subheader("1. Monitoramento de Estabilidade (KS)")
        st.markdown("O KS mede a capacidade do modelo de separar Bons de Maus. Se cair muito no OOT, o modelo 'quebrou'.")
        
        ks_data = []
        for s in safras_lista:
            sub = df_scored[df_scored['safra'] == s]
            if len(sub) > 10: # Minimo de dados
                try:
                    score_bons = sub[sub['mau_pagador'] == 0]['prob_modelo']
                    score_maus = sub[sub['mau_pagador'] == 1]['prob_modelo']
                    ks_val, _ = ks_2samp(score_bons, score_maus)
                    amostra_tipo = sub['amostra'].iloc[0]
                    ks_data.append({'safra': s, 'KS': ks_val, 'amostra': amostra_tipo})
                except: pass
        
        df_ks_plot = pd.DataFrame(ks_data)
        if not df_ks_plot.empty:
            fig_ks = px.line(df_ks_plot, x='safra', y='KS', markers=True, color='amostra', 
                             title="KS Temporal (Modelo LightGBM)", range_y=[0, 1],
                             color_discrete_map={'1. DES': 'blue', '2. OOT': 'red', '3. OOS': 'green'})
            fig_ks.add_hline(y=0.3, line_dash="dot", annotation_text="Piso Aceitável")
            st.plotly_chart(fig_ks, use_container_width=True)
            
        st.markdown("---")

        # --- 3.2 CURVA DE ESTRATÉGIA ---
        st.subheader("2. Curva de Estratégia (Trade-off)")
        st.markdown("Defina sua política: Quanto você quer aprovar vs. Qual Inadimplência aceita?")
        
        # Filtro de amostra para a curva
        filtro_amostra = st.radio("Calcular curva sobre:", ["Base Completa", "Apenas OOT (Mais realista)"], horizontal=True)
        
        df_curve_input = df_scored if filtro_amostra == "Base Completa" else df_scored[df_scored['amostra'] == '2. OOT']
        
        if len(df_curve_input) > 0:
            # Ordena do Menor Risco (Prob baixa) para Maior Risco
            df_sorted = df_curve_input.sort_values('prob_modelo', ascending=True)
            
            # Acumulados
            df_sorted['n'] = 1
            df_sorted['cum_total'] = df_sorted['n'].cumsum()
            df_sorted['cum_bad'] = df_sorted['mau_pagador'].cumsum()
            
            # Taxas
            total = len(df_sorted)
            df_sorted['taxa_aprovacao'] = df_sorted['cum_total'] / total
            df_sorted['bad_rate_acumulada'] = df_sorted['cum_bad'] / df_sorted['cum_total']
            
            # Simplificação visual (100 pontos)
            df_sorted['pct_aprov'] = (df_sorted['taxa_aprovacao']*100).astype(int)
            df_viz = df_sorted.groupby('pct_aprov')['bad_rate_acumulada'].max().reset_index()
            
            # Gráfico Interativo
            fig_strat = px.line(df_viz, x='pct_aprov', y='bad_rate_acumulada', 
                                title=f"Curva de Estratégia ({filtro_amostra})",
                                labels={'pct_aprov': '% Clientes Aprovados', 'bad_rate_acumulada': 'Bad Rate Esperada'})
            
            # Interação com Mouse
            fig_strat.update_traces(mode="lines+markers")
            fig_strat.update_layout(hovermode="x unified")
            fig_strat.update_yaxes(tickformat=".1%")
            st.plotly_chart(fig_strat, use_container_width=True)
            
            # --- CALCULADORA DE CORTE ---
            st.markdown("### 🧮 Simulador de Corte")
            col_calc1, col_calc2 = st.columns(2)
            with col_calc1:
                target_approval = st.slider("Quero aprovar X% da base:", 0, 100, 70)
            
            with col_calc2:
                # Busca o valor mais próximo no dataframe calculado
                resultado = df_viz.iloc[(df_viz['pct_aprov'] - target_approval).abs().argsort()[:1]]
                bad_rate_proj = resultado['bad_rate_acumulada'].values[0]
                
                st.markdown(f"""
                <div class="metric-card">
                    Se você aprovar <b>{target_approval}%</b> dos clientes:<br>
                    Sua inadimplência esperada será de <span class="kpi-number">{bad_rate_proj:.1%}</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.error("Sem dados suficientes na amostra OOT para gerar curva.")