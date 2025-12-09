import streamlit as st
import pandas as pd
import numpy as np
from faker import Faker

# Configuração
st.set_page_config(page_title="Gerador de Dataset de Crédito", layout="wide")
fake = Faker('pt_BR') # Gera dados brasileiros (CPF, Nomes BR)

st.title("🎲 Fábrica de Dados Sintéticos para Crédito")
st.markdown("""
Esta ferramenta gera um dataset fictício, mas com **lógica estatística**.
Usamos isso para treinar modelos de Machine Learning sem expor dados reais.
""")

# --- CONFIGURAÇÕES NA BARRA LATERAL ---
st.sidebar.header("Parâmetros da Geração")
n_samples = st.sidebar.number_input("Quantidade de Clientes", min_value=100, max_value=10000, value=1000, step=100)
taxa_inadimplencia = st.sidebar.slider("Taxa Média de Inadimplência Alvo (%)", 5, 50, 15) / 100

# --- FUNÇÃO GERADORA (O CÉREBRO) ---
def gerar_dataset(n):
    # 1. Dados Cadastrais (Aleatórios)
    dados = {
        'id_cliente': range(1, n + 1),
        'nome': [fake.name() for _ in range(n)],
        'idade': np.random.randint(18, 80, n),
    }
    
    # 2. Dados Financeiros (Com Distribuição Lógica)
    # Renda: Distribuição Log-Normal (mais realista para salários)
    dados['renda_mensal'] = np.random.lognormal(mean=8.0, sigma=0.6, size=n)
    dados['renda_mensal'] = np.round(dados['renda_mensal'], 2)
    
    # Dívida: Baseada na renda + um fator de aleatoriedade
    # Quem ganha mais, tende a ter mais crédito, mas varia muito
    fator_divida = np.random.uniform(0.1, 15.0, n) # Dívida de 10% a 1500% da renda mensal
    dados['divida_total'] = np.round(dados['renda_mensal'] * fator_divida, 2)
    
    # Score Bureau (Simulado): Inverso à dívida relativa
    ratio_divida = dados['divida_total'] / dados['renda_mensal']
    
    # Cria um score base de 1000 e subtrai pontos baseado na saúde financeira
    score = 900 - (ratio_divida * 20) + np.random.normal(0, 50, n) # + ruído
    dados['score_bureau'] = np.clip(score, 0, 1000).astype(int)
    
    # 3. Target (A Variável que queremos prever: Pagou ou não?)
    # Aqui criamos o PADRÃO para o modelo aprender.
    # Quanto menor o score e maior a dívida, maior a chance de default.
    
    # Probabilidade baseada nos dados (Sigmoide)
    prob_default = 1 / (1 + np.exp((dados['score_bureau'] - 400) / 100))
    
    # Ajuste fino para bater com a taxa alvo escolhida no slider
    fator_ajuste = taxa_inadimplencia / np.mean(prob_default)
    prob_default *= fator_ajuste
    
    # Gera 0 ou 1 baseado na probabilidade calculada
    dados['inadimplente'] = np.random.binomial(1, np.clip(prob_default, 0, 1))
    
    return pd.DataFrame(dados)

# --- INTERFACE ---
if st.button("🚀 Gerar Dataset Agora", type="primary"):
    with st.spinner("Fabricando clientes falsos..."):
        df = gerar_dataset(n_samples)
        
        # Mostra estatísticas
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Gerado", f"{len(df)} linhas")
        col2.metric("Inadimplência Real", f"{df['inadimplente'].mean():.1%}")
        col3.metric("Renda Média", f"R$ {df['renda_mensal'].mean():,.2f}")
        
        # Mostra Tabela
        st.dataframe(df, use_container_width=True)
        
        # Botão de Download (Para você usar no Excel ou Jupyter depois)
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="💾 Baixar CSV",
            data=csv,
            file_name="dados_credito_sinteticos.csv",
            mime="text/csv",
        )

# --- EXPLICAÇÃO EDUCACIONAL ---
st.markdown("---")
with st.expander("📚 Como esses dados foram gerados? (Importante para Modelagem)"):
    st.write("""
    Para que um modelo de IA funcione, ele precisa encontrar correlações. Se gerarmos tudo 100% aleatório (`random`), o modelo não aprende nada.
    
    **A lógica que embutimos aqui:**
    1. **Renda:** Usamos `lognormal`, pois na vida real poucas pessoas ganham milhões e muitas ganham pouco.
    2. **Dívida:** Criamos proporcional à renda.
    3. **Target (Inadimplente):** Não foi aleatório! Criamos uma fórmula onde *quem tem Score baixo tem maior probabilidade de ser marcado como 1*.
    
    Isso garante que, se você rodar uma Regressão Logística nesses dados, ela **vai** encontrar os coeficientes corretos.
    """)