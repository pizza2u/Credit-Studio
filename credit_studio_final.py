import streamlit as st
import pandas as pd
import numpy as np
import lightgbm as lgb
from faker import Faker
from scipy.stats import ks_2samp
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# --- CONFIGURAÇÃO ---
st.set_page_config(page_title="Credit Studio v8: Full Control", layout="wide", page_icon="🎛️")
fake = Faker('pt_BR')

st.markdown("""
<style>
    .metric-card { background-color: #f0f2f6; border-left: 5px solid #4e73df; padding: 15px; border-radius: 5px; color: #31333F; margin-bottom: 10px;}
    .kpi-title { font-size: 14px; font-weight: bold; }
    .kpi-value { font-size: 24px; font-weight: bold; color: #4e73df; }
</style>
""", unsafe_allow_html=True)

st.title("🎛️ Credit Studio: Controle Total")
st.markdown("Fluxo Completo: **Geração de Safras** -> **Tuning Avançado (LightGBM)** -> **Estabilidade e Estratégia**.")

tab_data, tab_model, tab_strategy = st.tabs(["1. Fábrica de Dados", "2. Treinamento Avançado", "3. Estratégia & Monitoramento"])

# ==============================================================================
# ABA 1: FÁBRICA DE DADOS
# ==============================================================================
with tab_data:
    st.header("🏭 Geração de Safras")
    
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        data_inicio = st.date_input("Início", datetime(2023, 1, 1))
        vol_safra = st.number_input("Clientes por Safra", 500, 5000, 1500)
    with col_d2:
        data_fim = st.date_input("Fim", datetime(2023, 12, 1))
        bad_rate_target = st.slider("Bad Rate Alvo (%)", 5, 50, 15) / 100

    safras_geradas = pd.date_range(start=data_inicio, end=data_fim, freq='MS').strftime("%Y-%m").tolist()
    
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        corte_oot = st.selectbox("Início do OOT", safras_geradas, index=int(len(safras_geradas)*0.7))
    with col_s2:
        safras_oos = st.multiselect("Safras OOS", safras_geradas)
        safras_val = st.multiselect("Safras VAL", safras_geradas)

    def gerar_safra_realista(safra, n, br_target):
        np.random.seed(int(safra.replace("-", "")))
        dados = { 'safra': [safra] * n, 'idade': np.random.randint(18, 80, n), 'renda': np.random.lognormal(8.2, 0.5, n).round(2) }
        dados['divida'] = (dados['renda'] * np.random.uniform(0.1, 15.0, n)).round(2)
        dados['score_bureau'] = np.clip(950 - (dados['divida']/dados['renda']*25) + np.random.normal(0, 40, n), 0, 1000).astype(int)
        
        drift = 0
        if safra >= corte_oot: drift = 0.25 
        
        prob_real = 1 / (1 + np.exp((dados['score_bureau'] - 450)/100 - drift))
        prob_real *= (br_target / prob_real.mean()) 
        dados['mau_pagador'] = np.random.binomial(1, np.clip(prob_real, 0, 1))
        return pd.DataFrame(dados)

    if st.button("🚀 Gerar Base", type="primary"):
        with st.spinner("Gerando..."):
            dfs = []
            for s in safras_geradas:
                df_temp = gerar_safra_realista(s, vol_safra, bad_rate_target)
                if s in safras_oos: df_temp['amostra'] = '3. OOS'
                elif s in safras_val: df_temp['amostra'] = '4. VAL'
                elif s < corte_oot: df_temp['amostra'] = '1. DES'
                else: df_temp['amostra'] = '2. OOT'
                dfs.append(df_temp)
            st.session_state['df_full'] = pd.concat(dfs, ignore_index=True)
            st.success("Dados gerados!")

    if 'df_full' in st.session_state:
        st.markdown("### 📊 Volumetria: Safra x Amostra")
        df_agrupado = st.session_state['df_full'].groupby(['safra', 'amostra']).size().reset_index(name='qtd')
        fig_vol = px.bar(df_agrupado, x='safra', y='qtd', color='amostra', 
                         title="Distribuição Temporal das Amostras",
                         labels={'qtd': 'Volume', 'safra': 'Safra'},
                         color_discrete_map={'1. DES':'#636EFA', '2. OOT':'#EF553B', '3. OOS':'#00CC96', '4. VAL':'#AB63FA'})
        st.plotly_chart(fig_vol, use_container_width=True)

# ==============================================================================
# ABA 2: TREINAMENTO AVANÇADO (AGORA COM TUDO DE VOLTA)
# ==============================================================================
with tab_model:
    st.header("🧠 Treinamento LightGBM")
    
    if 'df_full' not in st.session_state:
        st.warning("Gere os dados na Aba 1.")
    else:
        df = st.session_state['df_full']
        
        col_opt, col_exec = st.columns([1, 1.5])
        
        with col_opt:
            st.markdown("### ⚙️ Hiperparâmetros")
            
            # Parametros Essenciais
            n_estimators = st.number_input("Nº Árvores (n_estimators)", 50, 2000, 100, step=50)
            learning_rate = st.number_input("Learning Rate", 0.001, 0.5, 0.05, format="%.3f")
            max_depth = st.slider("Max Depth", -1, 15, 3)
            num_leaves = st.slider("Num Leaves", 10, 100, 31)
            
            # Parametros Avançados (Expander)
            with st.expander("🛠️ Avançado (Regularização & Amostragem)"):
                min_child_samples = st.slider("Min Data in Leaf", 10, 500, 20)
                subsample = st.slider("Subsample (Bagging)", 0.1, 1.0, 1.0)
                colsample_bytree = st.slider("Colsample (Features)", 0.1, 1.0, 1.0)
                reg_alpha = st.number_input("Reg Alpha (L1)", 0.0, 100.0, 0.0)
                reg_lambda = st.number_input("Reg Lambda (L2)", 0.0, 100.0, 0.0)
                scale_pos_weight = st.number_input("Scale Pos Weight", 1.0, 10.0, 1.0)

        with col_exec:
            st.markdown("### 🚀 Execução")
            
            # Checkbox de Data Leakage
            usar_tudo = st.checkbox("⚠️ Treinar com Base Completa (Incluir OOT/OOS)", value=False, help="Cuidado: Isso vicia o modelo (Overfitting)!")
            
            if st.button("Treinar Modelo", type="primary"):
                with st.spinner("Treinando LightGBM..."):
                    features = ['idade', 'renda', 'divida', 'score_bureau']
                    
                    # Seleção da Base de Treino
                    if usar_tudo:
                        df_train = df.copy()
                        msg_base = "Base Completa (DES+OOT+OOS)"
                    else:
                        df_train = df[df['amostra'] == '1. DES']
                        msg_base = "Apenas DES (Correto)"
                    
                    # Instancia o Modelo com TODOS os parâmetros
                    clf = lgb.LGBMClassifier(
                        n_estimators=n_estimators,
                        learning_rate=learning_rate,
                        max_depth=max_depth,
                        num_leaves=num_leaves,
                        min_child_samples=min_child_samples,
                        subsample=subsample,
                        colsample_bytree=colsample_bytree,
                        reg_alpha=reg_alpha,
                        reg_lambda=reg_lambda,
                        scale_pos_weight=scale_pos_weight,
                        verbose=-1, 
                        random_state=42
                    )
                    
                    clf.fit(df_train[features], df_train['mau_pagador'])
                    
                    # Scoring
                    df['prob_modelo'] = clf.predict_proba(df[features])[:, 1]
                    df['score_modelo'] = ((1 - df['prob_modelo']) * 1000).astype(int)
                    
                    st.session_state['df_scored'] = df
                    st.session_state['modelo'] = clf
                    st.success(f"Modelo treinado usando: {msg_base}")
                    
                    # Feature Importance Rápido
                    imp = pd.DataFrame({'Feat': features, 'Gain': clf.feature_importances_}).sort_values('Gain')
                    st.plotly_chart(px.bar(imp, x='Gain', y='Feat', orientation='h', height=200), use_container_width=True)

# ==============================================================================
# ABA 3: ESTRATÉGIA E MONITORAMENTO
# ==============================================================================
with tab_strategy:
    st.header("📈 Estratégia & Estabilidade")
    if 'df_scored' in st.session_state:
        df_scored = st.session_state['df_scored']
        
        def calc_ks(d):
            if len(d) < 10: return 0
            return ks_2samp(d[d['mau_pagador']==0]['prob_modelo'], d[d['mau_pagador']==1]['prob_modelo'])[0]

        # 1. KPIs de KS
        st.subheader("1. Performance (KS)")
        amostras = sorted(df_scored['amostra'].unique())
        cols = st.columns(len(amostras))
        for i, am in enumerate(amostras):
            ks = calc_ks(df_scored[df_scored['amostra'] == am])
            cor = "inverse" if ("OOT" in am and ks < 0.30) else "normal"
            cols[i].metric(f"KS {am}", f"{ks:.1%}", delta_color=cor)

        st.markdown("---")

        # 2. Estabilidade (Decis fixos na DES)
        st.subheader("2. Estabilidade (PSI Visual)")
        
        # Calcular cortes na DES
        df_des = df_scored[df_scored['amostra'] == '1. DES']
        if len(df_des) > 0:
            _, bins = pd.qcut(df_des['score_modelo'], q=10, retbins=True, duplicates='drop')
            bins[0] = -float('inf')
            bins[-1] = float('inf')
            labels_decil = [f"D{i+1}" for i in range(len(bins)-1)]
            
            df_scored['decil'] = pd.cut(df_scored['score_modelo'], bins=bins, labels=labels_decil)
            
            df_estab = df_scored.groupby(['amostra', 'decil']).size().reset_index(name='qtd')
            df_estab['total_amostra'] = df_estab.groupby('amostra')['qtd'].transform('sum')
            df_estab['pct'] = df_estab['qtd'] / df_estab['total_amostra']
            
            fig_estab = px.bar(df_estab, x='decil', y='pct', color='amostra', barmode='group',
                               title="Distribuição por Decis (Referência: DES)",
                               color_discrete_map={'1. DES':'#636EFA', '2. OOT':'#EF553B', '3. OOS':'#00CC96', '4. VAL':'#AB63FA'})
            fig_estab.add_hline(y=0.10, line_dash="dot", line_color="black")
            st.plotly_chart(fig_estab, use_container_width=True)
        else:
            st.warning("Base DES vazia ou insuficiente para calcular Decis.")

        st.markdown("---")
        
        # 3. Simulador e Curva
        col_ks_time, col_strat = st.columns([1, 1])
        
        with col_ks_time:
            st.subheader("3. KS Temporal")
            ks_mensal = []
            for s in sorted(df_scored['safra'].unique()):
                sub = df_scored[df_scored['safra'] == s]
                ks_mensal.append({'safra': s, 'KS': calc_ks(sub), 'amostra': sub['amostra'].iloc[0]})
            
            fig_ks = px.line(pd.DataFrame(ks_mensal), x='safra', y='KS', color='amostra', markers=True, range_y=[0,1],
                             color_discrete_map={'1. DES':'#636EFA', '2. OOT':'#EF553B', '3. OOS':'#00CC96', '4. VAL':'#AB63FA'})
            fig_ks.add_hline(y=0.3, line_dash="dot")
            st.plotly_chart(fig_ks, use_container_width=True)

        with col_strat:
            st.subheader("4. Simulador de Aprovação")
            target_approval = st.slider("Aprovar Top X%", 0, 100, 60)
            
            df_oot = df_scored[df_scored['amostra'] == '2. OOT'].copy()
            if df_oot.empty: df_oot = df_scored.copy()
            
            df_oot = df_oot.sort_values('score_modelo', ascending=False)
            corte_idx = int(len(df_oot) * (target_approval/100))
            corte_idx = min(corte_idx, len(df_oot)-1)
            
            # Gráfico Rápido
            df_oot['cum_bad'] = df_oot['mau_pagador'].cumsum()
            df_oot['n'] = np.arange(1, len(df_oot)+1)
            df_oot['tx_aprov'] = df_oot['n'] / len(df_oot) * 100
            df_oot['tx_bad'] = df_oot['cum_bad'] / df_oot['n']
            
            df_viz = df_oot.groupby(df_oot['tx_aprov'].astype(int))['tx_bad'].max().reset_index()
            
            fig_strat = px.line(df_viz, x='tx_aprov', y='tx_bad', title="Bad Rate x Aprovação")
            fig_strat.add_vline(x=target_approval, line_dash="dash", line_color="red")
            
            # Valor Projetado
            bad_proj = df_viz[df_viz['tx_aprov'] == target_approval]['tx_bad'].values
            bad_proj = bad_proj[0] if len(bad_proj) > 0 else 0
            
            st.metric("Inadimplência Projetada", f"{bad_proj:.2%}")
            st.plotly_chart(fig_strat, use_container_width=True)