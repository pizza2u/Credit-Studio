import streamlit as st
import pandas as pd
import numpy as np
from faker import Faker
from scipy.stats import ks_2samp
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# Configuração da Página
st.set_page_config(page_title="Credit Strategy Studio", layout="wide", page_icon="📈")
fake = Faker('pt_BR')

# --- CSS PERSONALIZADO ---
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        border-left: 5px solid #4e73df;
        padding: 15px;
        border-radius: 5px;
        color: #000;
    }
</style>
""", unsafe_allow_html=True)

st.title("📈 Credit Strategy Studio: Geração e Safra")
st.markdown("Gerador de dados sintéticos com controle de **Safras (Vintages)**, definição de **Amostras** e curvas de **Estratégia**.")

# ==============================================================================
# 1. BARRA LATERAL: CONFIGURAÇÃO DE SAFRAS E AMOSTRAS
# ==============================================================================
st.sidebar.header("🗓️ Configuração Temporal")

# Definição do Período
data_inicio = st.sidebar.date_input("Início da Geração", datetime(2023, 1, 1))
data_fim = st.sidebar.date_input("Fim da Geração", datetime(2023, 12, 1))

# Gerar lista de meses (Safras)
safras = pd.date_range(start=data_inicio, end=data_fim, freq='MS').strftime("%Y-%m").tolist()

st.sidebar.markdown("---")
st.sidebar.header("🧪 Definição de Amostras")

# 1. Definição do Corte DES/OOT
corte_oot = st.sidebar.selectbox(
    "A partir de qual safra começa a OOT?",
    options=safras,
    index=int(len(safras)*0.7) if len(safras) > 0 else 0
)

# 2. Exceções (OOS e VAL)
st.sidebar.markdown("**Amostras Específicas (Opcional)**")
# Removemos a safra de corte das opções para evitar confusão, mas é opcional
safras_disponiveis = [s for s in safras]

safras_oos = st.sidebar.multiselect("Definir safras como OOS (Out of Sample)", options=safras_disponiveis)
safras_val = st.sidebar.multiselect("Definir safras como VAL (Validação)", options=safras_disponiveis)

st.sidebar.markdown("---")
st.sidebar.header("📊 Volumetria")
vol_mensal = st.sidebar.number_input("Clientes por Safra", 100, 5000, 1000, step=100)
bad_rate_target = st.sidebar.slider("Taxa de Inadimplência Alvo (%)", 5, 50, 15) / 100

# ==============================================================================
# 2. FUNÇÃO GERADORA (ADAPTADA PARA SAFRAS)
# ==============================================================================
def gerar_safra(safra_str, n_rows, target_bad_rate):
    """Gera dados para um mês específico."""
    
    # Adicionamos uma "tendência" baseada no tempo para simular instabilidade (drift)
    # Ex: Safras mais recentes têm score ligeiramente pior (simulando crise)
    month_seed = int(safra_str.replace("-", ""))
    np.random.seed(month_seed) 
    
    # 1. Dados Básicos
    dados = {
        'safra': [safra_str] * n_rows,
        'id_cliente': range(1, n_rows + 1), # IDs reiniciam por safra ou globais? Aqui simplificado.
        'idade': np.random.randint(18, 80, n_rows),
    }
    
    # 2. Financeiro
    # Renda LogNormal
    dados['renda'] = np.random.lognormal(8.0, 0.6, n_rows).round(2)
    
    # Dívida (Correlacionada com Renda)
    fator_divida = np.random.uniform(0.1, 15.0, n_rows)
    dados['divida'] = (dados['renda'] * fator_divida).round(2)
    
    # 3. Score Bureau (Sintético)
    ratio = dados['divida'] / dados['renda']
    # Introduzindo um pequeno "Drift" aleatório por safra no score
    drift_safra = np.random.normal(0, 15) 
    score_raw = 900 - (ratio * 20) + np.random.normal(0, 50, n_rows) + drift_safra
    dados['score'] = np.clip(score_raw, 0, 1000).astype(int)
    
    # 4. Target (Inadimplência)
    # Probabilidade baseada no score (Sigmoide)
    prob_default = 1 / (1 + np.exp((dados['score'] - 400) / 100))
    
    # Ajuste de taxa
    fator = target_bad_rate / np.mean(prob_default)
    prob_default *= fator
    dados['inadimplente'] = np.random.binomial(1, np.clip(prob_default, 0, 1))
    
    return pd.DataFrame(dados)

# ==============================================================================
# 3. LÓGICA DE EXECUÇÃO E CLASSIFICAÇÃO
# ==============================================================================
if st.button("🚀 Gerar Base Estruturada", type="primary"):
    
    lista_dfs = []
    
    # Barra de progresso visual
    progress_bar = st.progress(0)
    
    for i, safra in enumerate(safras):
        # 1. Gera os dados brutos da safra
        df_safra = gerar_safra(safra, vol_mensal, bad_rate_target)
        
        # 2. Aplica a Lógica de Amostra (DES, OOT, OOS, VAL)
        if safra in safras_oos:
            df_safra['amostra'] = '3. OOS'
        elif safra in safras_val:
            df_safra['amostra'] = '4. VAL'
        elif safra < corte_oot:
            df_safra['amostra'] = '1. DES'
        else:
            df_safra['amostra'] = '2. OOT'
            
        lista_dfs.append(df_safra)
        progress_bar.progress((i + 1) / len(safras))
        
    # Consolida tudo
    df_full = pd.concat(lista_dfs, ignore_index=True)
    st.success(f"Dataset gerado com {len(df_full):,} registros distribuídos em {len(safras)} safras.")

    # ==============================================================================
    # 4. DASHBOARD ESTRATÉGICO
    # ==============================================================================
    
    # --- A. VISÃO GERAL DAS AMOSTRAS ---
    st.subheader("1. Distribuição das Amostras por Safra")
    
    df_agrupado = df_full.groupby(['safra', 'amostra']).size().reset_index(name='contagem')
    fig_bar = px.bar(df_agrupado, x='safra', y='contagem', color='amostra', 
                     title="Volumetria e Quebra de Amostras",
                     color_discrete_map={'1. DES': '#636EFA', '2. OOT': '#EF553B', '3. OOS': '#00CC96', '4. VAL': '#AB63FA'})
    st.plotly_chart(fig_bar, use_container_width=True)

    # --- B. MONITORAMENTO DE KS POR SAFRA ---
    st.subheader("2. Estabilidade do Modelo (KS por Safra)")
    
    ks_results = []
    for safra in safras:
        df_temp = df_full[df_full['safra'] == safra]
        try:
            bons = df_temp[df_temp['inadimplente'] == 0]['score']
            maus = df_temp[df_temp['inadimplente'] == 1]['score']
            ks_stat, _ = ks_2samp(bons, maus)
            amostra_tipo = df_temp['amostra'].iloc[0]
            ks_results.append({'safra': safra, 'KS': ks_stat, 'amostra': amostra_tipo})
        except ValueError:
            pass # Caso alguma safra não tenha bons ou maus suficientes
            
    df_ks = pd.DataFrame(ks_results)
    
    if not df_ks.empty:
        fig_ks = px.line(df_ks, x='safra', y='KS', markers=True, color='amostra',
                         title="Evolução do KS (Poder de Separação) ao Longo do Tempo",
                         range_y=[0, 1])
        # Adiciona linha de corte aceitável
        fig_ks.add_hline(y=0.30, line_dash="dot", annotation_text="KS Mínimo (30%)", annotation_position="bottom right")
        st.plotly_chart(fig_ks, use_container_width=True)
    
    # --- C. CURVA DE ESTRATÉGIA (BAD RATE x APROVAÇÃO) ---
    st.subheader("3. Curva de Eficiência (Strategy Curve)")
    st.markdown("""
    Esta curva responde à pergunta: **"Se eu aprovar X% da base (ordenada pelo score), qual será minha taxa de Inadimplência?"**
    """)
    
    # Seletor para ver a curva Global ou por Amostra
    visao_curva = st.radio("Visualizar Curva:", ["Global (Todas as Safras)", "Por Amostra"])
    
    def calcular_curva_estrategia(dataframe):
        # 1. Ordenar por Score (Decrescente - Melhores primeiro)
        df_sorted = dataframe.sort_values(by='score', ascending=False).copy()
        
        # 2. Criar Acumulados
        df_sorted['n'] = 1
        df_sorted['cum_total'] = df_sorted['n'].cumsum()
        df_sorted['cum_bad'] = df_sorted['inadimplente'].cumsum()
        
        # 3. Calcular Taxas
        total_rows = len(df_sorted)
        # Eixo X: % de Aprovação (do topo para baixo)
        df_sorted['taxa_aprovacao'] = df_sorted['cum_total'] / total_rows
        # Eixo Y: Bad Rate acumulado naquele corte
        df_sorted['bad_rate_acumulada'] = df_sorted['cum_bad'] / df_sorted['cum_total']
        
        # Simplificar para plotagem (pegar 100 pontos percentuais para não ficar pesado)
        df_sorted['aprovacao_pct'] = (df_sorted['taxa_aprovacao'] * 100).astype(int)
        df_plot = df_sorted.groupby('aprovacao_pct')['bad_rate_acumulada'].max().reset_index()
        
        return df_plot

    if visao_curva == "Global (Todas as Safras)":
        df_curve = calcular_curva_estrategia(df_full)
        fig_strat = px.line(df_curve, x='aprovacao_pct', y='bad_rate_acumulada', 
                            title="Curva Global: Taxa de Aprovação vs. Inadimplência Esperada",
                            labels={'aprovacao_pct': '% Clientes Aprovados', 'bad_rate_acumulada': '% Inadimplência da Carteira'})
    else:
        # Calcular uma curva para cada amostra
        dfs_curves = []
        for am in df_full['amostra'].unique():
            sub_df = df_full[df_full['amostra'] == am]
            if len(sub_df) > 0:
                c = calcular_curva_estrategia(sub_df)
                c['amostra'] = am
                dfs_curves.append(c)
        
        df_curves_all = pd.concat(dfs_curves)
        fig_strat = px.line(df_curves_all, x='aprovacao_pct', y='bad_rate_acumulada', color='amostra',
                            title="Curva por Amostra: Taxa de Aprovação vs. Inadimplência Esperada")

    # Melhorar visualização do gráfico
    fig_strat.update_layout(xaxis_title="% Base Aprovada (Corte no Score)", yaxis_title="% Inadimplência (Bad Rate)", hovermode="x unified")
    fig_strat.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig_strat, use_container_width=True)

    # --- D. DADOS PARA DOWNLOAD ---
    st.markdown("---")
    csv = df_full.to_csv(index=False).encode('utf-8')
    st.download_button(label="💾 Baixar Dataset Completo (CSV)", data=csv, file_name="base_credito_safrada.csv", mime="text/csv")

else:
    st.info("Configure as safras na barra lateral e clique em 'Gerar Base Estruturada' para começar.")