"""
Dashboard de Análise de Notícias de Altamira
Painel Streamlit com múltiplas abas para visualização de dados
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import numpy as np
import streamlit.components.v1 as components
from pyvis.network import Network
import tempfile
import os

# ============================================
# CONFIGURAÇÃO DA PÁGINA
# ============================================
st.set_page_config(
    page_title="📰 Altamira News Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# ESTILOS CSS CUSTOMIZADOS
# ============================================
st.markdown("""
<style>
    /* Tema escuro premium */
    .stApp {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0d0d1f 100%);
    }
    
    /* Cards de métricas */
    .metric-card {
        background: linear-gradient(145deg, rgba(30, 30, 60, 0.8), rgba(20, 20, 45, 0.9));
        border: 1px solid rgba(100, 100, 200, 0.2);
        border-radius: 16px;
        padding: 24px;
        margin: 8px 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #6366f1, #8b5cf6, #a855f7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
    }
    
    .metric-label {
        color: #94a3b8;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Título principal */
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        text-align: center;
        background: linear-gradient(90deg, #6366f1, #8b5cf6, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
        padding: 20px 0;
    }
    
    .subtitle {
        text-align: center;
        color: #64748b;
        font-size: 1.1rem;
        margin-bottom: 30px;
    }
    
    /* Tabs customizadas */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(30, 30, 60, 0.5);
        border-radius: 12px;
        padding: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px;
        color: #94a3b8;
        padding: 12px 24px;
        font-weight: 500;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white !important;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a3e 0%, #0f0f23 100%);
        border-right: 1px solid rgba(100, 100, 200, 0.2);
    }
    
    /* DataFrames */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }
    
    /* Gráficos */
    .js-plotly-plot {
        border-radius: 12px;
    }
    
    /* Divisor */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(100, 100, 200, 0.3), transparent);
        margin: 30px 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# FUNÇÕES DE CARREGAMENTO E PROCESSAMENTO
# ============================================
@st.cache_data(ttl=3600)
def load_data():
    """Carrega e processa os dados do CSV"""
    df = pd.read_csv('Altamira Notícias - Página1.csv', encoding='utf-8')
    
    # Converter data_publicacao para datetime
    df['data_publicacao'] = pd.to_datetime(df['data_publicacao'], errors='coerce')
    
    # Converter valor_monetario para numérico
    df['valor_monetario'] = pd.to_numeric(df['valor_monetario'], errors='coerce').fillna(0)
    
    # Extrair mês e ano
    df['mes_ano'] = df['data_publicacao'].dt.to_period('M').astype(str)
    df['ano'] = df['data_publicacao'].dt.year
    df['mes'] = df['data_publicacao'].dt.month
    df['dia_semana'] = df['data_publicacao'].dt.day_name()
    
    return df

def create_metric_card(value, label, icon="📊"):
    """Cria um card de métrica estilizado"""
    return f"""
    <div class="metric-card">
        <div style="font-size: 1.5rem; margin-bottom: 8px;">{icon}</div>
        <div class="metric-value">{value:,}</div>
        <div class="metric-label">{label}</div>
    </div>
    """

def get_all_institutions(df):
    """Agrupa todas as instituições citadas"""
    inst_cols = ['instituicao_citada1', 'instituicao_citada2', 'instituicao_citada3', 
                 'instituicao_citada4', 'instituicao_citada5']
    all_inst = []
    for col in inst_cols:
        if col in df.columns:
            all_inst.extend(df[col].dropna().tolist())
    return pd.Series(all_inst)

def get_all_micro_temas(df):
    """Agrupa todos os micro temas"""
    micro_cols = ['micro_tema1', 'micro_tema2', 'micro_tema3']
    all_micro = []
    for col in micro_cols:
        if col in df.columns:
            all_micro.extend(df[col].dropna().tolist())
    return pd.Series(all_micro)

# ============================================
# PALETA DE CORES
# ============================================
COLORS = {
    'primary': '#6366f1',
    'secondary': '#8b5cf6',
    'accent': '#ec4899',
    'success': '#10b981',
    'warning': '#f59e0b',
    'danger': '#ef4444',
    'info': '#3b82f6',
    'gradient': ['#6366f1', '#8b5cf6', '#a855f7', '#d946ef', '#ec4899']
}

SENTIMENT_COLORS = {
    'Positivo': '#10b981',
    'Negativo': '#ef4444',
    'Neutro': '#64748b',
    'Misto': '#f59e0b'
}

# ============================================
# CARREGAMENTO DOS DADOS
# ============================================
try:
    df = load_data()
    data_loaded = True
except Exception as e:
    st.error(f"❌ Erro ao carregar dados: {e}")
    data_loaded = False
    df = pd.DataFrame()

# ============================================
# CABEÇALHO PRINCIPAL
# ============================================
st.markdown('<h1 class="main-title">📰 Altamira News Analytics</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Painel de Inteligência para Análise de Notícias da Região de Altamira/PA</p>', unsafe_allow_html=True)

if data_loaded:
    # ============================================
    # SIDEBAR - FILTROS
    # ============================================
    with st.sidebar:
        st.markdown("### 🎛️ Filtros")
        st.markdown("---")
        
        # Filtro de fonte
        fontes = ['Todas'] + sorted(df['fonte'].dropna().unique().tolist())
        fonte_selecionada = st.selectbox("📡 Fonte", fontes)
        
        # Filtro de período
        if df['data_publicacao'].notna().any():
            min_date = df['data_publicacao'].min().date()
            max_date = df['data_publicacao'].max().date()
            date_range = st.date_input(
                "📅 Período",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date
            )
        else:
            date_range = None
        
        # Filtro de sentimento
        sentimentos = ['Todos'] + sorted(df['sentimento'].dropna().unique().tolist())
        sentimento_selecionado = st.selectbox("😊 Sentimento", sentimentos)
        
        # Filtro de macro tema
        macro_temas = ['Todos'] + sorted(df['macro_tema'].dropna().unique().tolist())
        macro_tema_selecionado = st.selectbox("🏷️ Macro Tema", macro_temas)
        
        st.markdown("---")
        st.markdown("### 📈 Resumo Rápido")
        st.metric("Total de Matérias", f"{len(df):,}")
        st.metric("Fontes Ativas", df['fonte'].nunique())
        st.metric("Período", f"{df['data_publicacao'].min().strftime('%d/%m/%Y') if df['data_publicacao'].notna().any() else 'N/A'}")
    
    # Aplicar filtros
    df_filtered = df.copy()
    
    if fonte_selecionada != 'Todas':
        df_filtered = df_filtered[df_filtered['fonte'] == fonte_selecionada]
    
    if date_range and len(date_range) == 2:
        df_filtered = df_filtered[
            (df_filtered['data_publicacao'].dt.date >= date_range[0]) &
            (df_filtered['data_publicacao'].dt.date <= date_range[1])
        ]
    
    if sentimento_selecionado != 'Todos':
        df_filtered = df_filtered[df_filtered['sentimento'] == sentimento_selecionado]
    
    if macro_tema_selecionado != 'Todos':
        df_filtered = df_filtered[df_filtered['macro_tema'] == macro_tema_selecionado]

    # ============================================
    # ABAS PRINCIPAIS
    # ============================================
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Estatísticas Gerais",
        "📅 Linha do Tempo",
        "🏛️ Instituições",
        "🎯 Macro Temas",
        "🔬 Micro Temas"
    ])
    
    # ============================================
    # ABA 1: ESTATÍSTICAS GERAIS
    # ============================================
    with tab1:
        st.markdown("## 📊 Visão Geral")
        st.markdown("---")
        
        # Métricas principais
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.markdown(create_metric_card(len(df_filtered), "Total de Matérias", "📰"), unsafe_allow_html=True)
        
        with col2:
            st.markdown(create_metric_card(df_filtered['fonte'].nunique(), "Fontes", "📡"), unsafe_allow_html=True)
        
        with col3:
            st.markdown(create_metric_card(df_filtered['macro_tema'].nunique(), "Macro Temas", "🎯"), unsafe_allow_html=True)
        
        with col4:
            instituicoes_unicas = get_all_institutions(df_filtered).nunique()
            st.markdown(create_metric_card(instituicoes_unicas, "Instituições Citadas", "🏛️"), unsafe_allow_html=True)
        
        with col5:
            valores = pd.to_numeric(df_filtered['valor_monetario'], errors='coerce').fillna(0)
            total_valores = int((valores > 0).sum())
            st.markdown(create_metric_card(total_valores, "Menções Monetárias", "💰"), unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Gráficos de distribuição
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📡 Distribuição por Fonte")
            fonte_counts = df_filtered['fonte'].value_counts().reset_index()
            fonte_counts.columns = ['Fonte', 'Quantidade']
            
            fig_fonte = px.pie(
                fonte_counts,
                values='Quantidade',
                names='Fonte',
                hole=0.4,
                color_discrete_sequence=px.colors.sequential.Purples_r
            )
            fig_fonte.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                showlegend=True,
                legend=dict(orientation="h", y=-0.1)
            )
            st.plotly_chart(fig_fonte, use_container_width=True)
        
        with col2:
            st.markdown("### 😊 Distribuição por Sentimento")
            sent_counts = df_filtered['sentimento'].value_counts().reset_index()
            sent_counts.columns = ['Sentimento', 'Quantidade']
            
            # Mapear cores
            colors = [SENTIMENT_COLORS.get(s, '#64748b') for s in sent_counts['Sentimento']]
            
            fig_sent = px.bar(
                sent_counts,
                x='Sentimento',
                y='Quantidade',
                color='Sentimento',
                color_discrete_map=SENTIMENT_COLORS
            )
            fig_sent.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                showlegend=False,
                xaxis=dict(gridcolor='rgba(100,100,200,0.1)'),
                yaxis=dict(gridcolor='rgba(100,100,200,0.1)')
            )
            st.plotly_chart(fig_sent, use_container_width=True)
        
        # Análise temporal resumida
        st.markdown("### 📈 Evolução Mensal de Publicações")
        
        monthly_data = df_filtered.groupby('mes_ano').size().reset_index(name='Quantidade')
        monthly_data = monthly_data.sort_values('mes_ano')
        
        fig_monthly = px.area(
            monthly_data,
            x='mes_ano',
            y='Quantidade',
            color_discrete_sequence=[COLORS['primary']]
        )
        fig_monthly.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            xaxis=dict(title='Mês/Ano', gridcolor='rgba(100,100,200,0.1)'),
            yaxis=dict(title='Quantidade de Matérias', gridcolor='rgba(100,100,200,0.1)')
        )
        fig_monthly.update_traces(
            fill='tozeroy',
            fillgradient=dict(type='vertical', colorscale=[[0, 'rgba(99,102,241,0.1)'], [1, 'rgba(99,102,241,0.6)']])
        )
        st.plotly_chart(fig_monthly, use_container_width=True)
        
        # Tabela de dados recentes
        st.markdown("### 📋 Matérias Recentes")
        recent_cols = ['titulo_materia', 'fonte', 'data_publicacao', 'macro_tema', 'sentimento']
        recent_df = df_filtered[recent_cols].head(10)
        st.dataframe(recent_df, use_container_width=True, height=400)
    
    # ============================================
    # ABA 2: LINHA DO TEMPO
    # ============================================
    with tab2:
        st.markdown("## 📅 Linha do Tempo de Publicações")
        st.markdown("---")
        
        # Gráfico de barras empilhadas por data e fonte
        st.markdown("### 📊 Quantidade de Matérias por Data (por Fonte)")
        
        daily_by_source = df_filtered.groupby([df_filtered['data_publicacao'].dt.date, 'fonte']).size().reset_index(name='Quantidade')
        daily_by_source.columns = ['Data', 'Fonte', 'Quantidade']
        
        fig_timeline = px.bar(
            daily_by_source,
            x='Data',
            y='Quantidade',
            color='Fonte',
            barmode='stack',
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig_timeline.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            xaxis=dict(title='Data', gridcolor='rgba(100,100,200,0.1)'),
            yaxis=dict(title='Quantidade de Matérias', gridcolor='rgba(100,100,200,0.1)'),
            legend=dict(orientation="h", y=1.1),
            height=500
        )
        st.plotly_chart(fig_timeline, use_container_width=True)
        
        # Agregação semanal
        st.markdown("### 📆 Agregação Semanal")
        df_filtered['semana'] = df_filtered['data_publicacao'].dt.isocalendar().week
        df_filtered['ano_semana'] = df_filtered['data_publicacao'].dt.strftime('%Y-W%W')
        
        weekly_by_source = df_filtered.groupby(['ano_semana', 'fonte']).size().reset_index(name='Quantidade')
        
        fig_weekly = px.bar(
            weekly_by_source,
            x='ano_semana',
            y='Quantidade',
            color='fonte',
            barmode='group',
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig_weekly.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            xaxis=dict(title='Semana', gridcolor='rgba(100,100,200,0.1)', tickangle=45),
            yaxis=dict(title='Quantidade', gridcolor='rgba(100,100,200,0.1)'),
            legend=dict(orientation="h", y=1.15),
            height=450
        )
        st.plotly_chart(fig_weekly, use_container_width=True)
        
        # Heatmap por dia da semana e hora
        st.markdown("### 🗓️ Padrão de Publicação (Dia da Semana)")
        
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        day_counts = df_filtered['dia_semana'].value_counts().reindex(day_order).fillna(0).reset_index()
        day_counts.columns = ['Dia', 'Quantidade']
        
        # Traduzir dias
        day_translate = {
            'Monday': 'Segunda', 'Tuesday': 'Terça', 'Wednesday': 'Quarta',
            'Thursday': 'Quinta', 'Friday': 'Sexta', 'Saturday': 'Sábado', 'Sunday': 'Domingo'
        }
        day_counts['Dia'] = day_counts['Dia'].map(day_translate)
        
        fig_days = px.bar(
            day_counts,
            x='Dia',
            y='Quantidade',
            color='Quantidade',
            color_continuous_scale='Purples'
        )
        fig_days.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            xaxis=dict(gridcolor='rgba(100,100,200,0.1)'),
            yaxis=dict(gridcolor='rgba(100,100,200,0.1)'),
            coloraxis_showscale=False
        )
        st.plotly_chart(fig_days, use_container_width=True)
        
        # MAPA DE CALOR SEMANAL
        st.markdown("### 🔥 Mapa de Calor Semanal")
        st.markdown("*Intensidade de publicações por dia da semana ao longo das semanas*")
        
        # Preparar dados para heatmap semanal
        df_heatmap = df_filtered.copy()
        df_heatmap['semana_num'] = df_heatmap['data_publicacao'].dt.isocalendar().week
        df_heatmap['ano'] = df_heatmap['data_publicacao'].dt.year
        df_heatmap['dia_num'] = df_heatmap['data_publicacao'].dt.dayofweek  # 0=Segunda, 6=Domingo
        
        # Agrupar por semana e dia
        heatmap_data = df_heatmap.groupby(['ano', 'semana_num', 'dia_num']).size().reset_index(name='count')
        
        # Criar identificador único de semana
        heatmap_data['semana_label'] = heatmap_data['ano'].astype(str) + '-S' + heatmap_data['semana_num'].astype(str).str.zfill(2)
        
        # Pivot para formato de heatmap
        heatmap_pivot = heatmap_data.pivot_table(
            index='dia_num', 
            columns='semana_label', 
            values='count', 
            fill_value=0
        )
        
        # Ordenar semanas
        heatmap_pivot = heatmap_pivot.reindex(columns=sorted(heatmap_pivot.columns))
        
        # Pegar apenas as últimas 12 semanas para melhor visualização
        if len(heatmap_pivot.columns) > 12:
            heatmap_pivot = heatmap_pivot[heatmap_pivot.columns[-12:]]
        
        # Nomes dos dias em português
        dias_pt = ['Segunda', 'Terça', 'Quarta', 'Quinta', 'Sexta', 'Sábado', 'Domingo']
        
        fig_heatmap = go.Figure(data=go.Heatmap(
            z=heatmap_pivot.values,
            x=heatmap_pivot.columns.tolist(),
            y=dias_pt,
            colorscale=[
                [0, 'rgba(15, 15, 35, 0.8)'],      # Escuro (tema do app)
                [0.25, '#4c1d95'],                  # Roxo escuro
                [0.5, '#7c3aed'],                   # Roxo médio
                [0.75, '#a855f7'],                  # Roxo claro
                [1, '#e879f9']                      # Rosa vibrante
            ],
            hoverongaps=False,
            hovertemplate='Semana: %{x}<br>Dia: %{y}<br>Matérias: %{z}<extra></extra>'
        ))
        
        fig_heatmap.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            xaxis=dict(
                title='Semana',
                tickangle=45,
                gridcolor='rgba(100,100,200,0.1)'
            ),
            yaxis=dict(
                title='Dia da Semana',
                gridcolor='rgba(100,100,200,0.1)'
            ),
            height=400
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # ============================================
    # ABA 3: INSTITUIÇÕES
    # ============================================
    with tab3:
        st.markdown("## 🏛️ Análise de Instituições")
        st.markdown("---")
        
        # Coletar todas as instituições
        inst_cols = ['instituicao_citada1', 'instituicao_citada2', 'instituicao_citada3', 
                     'instituicao_citada4', 'instituicao_citada5']
        
        # Criar DataFrame de instituições com informações associadas
        inst_data = []
        for idx, row in df_filtered.iterrows():
            for col in inst_cols:
                if pd.notna(row.get(col)):
                    val_mon = row.get('valor_monetario', 0)
                    val_mon = float(val_mon) if pd.notna(val_mon) and str(val_mon).replace('.','',1).replace('-','',1).isdigit() else 0
                    inst_data.append({
                        'instituicao': row[col],
                        'fonte': row['fonte'],
                        'sentimento': row['sentimento'],
                        'valor_monetario': val_mon,
                        'macro_tema': row['macro_tema']
                    })
        
        df_inst = pd.DataFrame(inst_data)
        
        if not df_inst.empty:
            # Top 20 instituições
            st.markdown("### 🏆 Top 20 Instituições Mais Citadas")
            
            top_inst = df_inst['instituicao'].value_counts().head(20).reset_index()
            top_inst.columns = ['Instituição', 'Citações']
            
            fig_top = px.bar(
                top_inst,
                x='Citações',
                y='Instituição',
                orientation='h',
                color='Citações',
                color_continuous_scale='Viridis'
            )
            fig_top.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                xaxis=dict(gridcolor='rgba(100,100,200,0.1)'),
                yaxis=dict(autorange='reversed'),
                height=600,
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_top, use_container_width=True)
            
            # GRÁFICO DE REDES DINÂMICO
            st.markdown("### 🕸️ Rede de Conexões entre Instituições")
            st.markdown("*Selecione e arraste as instituições para explorar as conexões*")
            
            # Seletor de instituição central
            top_inst_list = top_inst['Instituição'].tolist()
            instituicao_central = st.selectbox(
                "🎯 Selecione uma instituição para centralizar:",
                options=['Todas (Top 15)'] + top_inst_list[:20],
                key='inst_network_select'
            )
            
            # Criar rede de instituições baseada em co-ocorrência em matérias
            net = Network(
                height='600px',
                width='100%',
                bgcolor='#0f0f23',
                font_color='white'
            )
            
            # Configurar física para interatividade
            net.set_options("""
            var options = {
              "nodes": {
                "borderWidth": 2,
                "borderWidthSelected": 4,
                "font": {"size": 14, "color": "white"}
              },
              "edges": {
                "color": {"inherit": true},
                "smooth": {"type": "continuous"}
              },
              "physics": {
                "enabled": true,
                "barnesHut": {
                  "gravitationalConstant": -30000,
                  "centralGravity": 0.3,
                  "springLength": 200,
                  "springConstant": 0.05,
                  "damping": 0.09
                },
                "stabilization": {
                  "enabled": true,
                  "iterations": 150
                }
              },
              "interaction": {
                "dragNodes": true,
                "dragView": true,
                "zoomView": true,
                "hover": true
              }
            }
            """)
            
            # Construir dados de co-ocorrência
            inst_pairs = {}
            for idx, row in df_filtered.iterrows():
                row_insts = []
                for col in inst_cols:
                    if pd.notna(row.get(col)):
                        row_insts.append(row[col])
                
                # Criar pares de instituições que aparecem na mesma matéria
                for i, inst1 in enumerate(row_insts):
                    for inst2 in row_insts[i+1:]:
                        if inst1 != inst2:
                            pair = tuple(sorted([inst1, inst2]))
                            inst_pairs[pair] = inst_pairs.get(pair, 0) + 1
            
            # Definir instituições a mostrar
            if instituicao_central == 'Todas (Top 15)':
                insts_to_show = set(top_inst_list[:15])
            else:
                # Mostrar instituição selecionada e suas conexões
                insts_to_show = {instituicao_central}
                for (inst1, inst2), count in inst_pairs.items():
                    if instituicao_central in (inst1, inst2):
                        insts_to_show.add(inst1)
                        insts_to_show.add(inst2)
                # Limitar a 20 conexões
                if len(insts_to_show) > 20:
                    insts_to_show = set(list(insts_to_show)[:20])
            
            # Cores para nós baseadas em citações
            inst_citation_counts = df_inst['instituicao'].value_counts().to_dict()
            max_citations = max(inst_citation_counts.values()) if inst_citation_counts else 1
            
            # Adicionar nós
            for inst in insts_to_show:
                citations = inst_citation_counts.get(inst, 1)
                size = 15 + (citations / max_citations) * 40
                
                # Cor baseada em citações (gradiente roxo/rosa)
                intensity = citations / max_citations
                if inst == instituicao_central and instituicao_central != 'Todas (Top 15)':
                    color = '#ec4899'  # Rosa destaque
                elif intensity > 0.7:
                    color = '#a855f7'  # Roxo claro
                elif intensity > 0.4:
                    color = '#8b5cf6'  # Roxo médio
                else:
                    color = '#6366f1'  # Roxo
                
                net.add_node(
                    inst, 
                    label=inst[:25] + '...' if len(inst) > 25 else inst,
                    title=f"{inst}\nCitações: {citations}",
                    size=size,
                    color=color
                )
            
            # Adicionar arestas
            for (inst1, inst2), count in inst_pairs.items():
                if inst1 in insts_to_show and inst2 in insts_to_show:
                    width = min(1 + count * 0.5, 8)
                    net.add_edge(inst1, inst2, value=count, title=f"Co-ocorrências: {count}", width=width)
            
            # Salvar e exibir - compatível com Windows
            temp_path = os.path.join(tempfile.gettempdir(), f'network_graph_{id(net)}.html')
            net.save_graph(temp_path)
            with open(temp_path, 'r', encoding='utf-8') as html_file:
                html_content = html_file.read()
            try:
                os.unlink(temp_path)
            except:
                pass  # Ignorar erros de permissão no Windows
            
            components.html(html_content, height=620, scrolling=False)
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Sentimento por instituição (top 10)
                st.markdown("### 😊 Sentimento por Instituição (Top 10)")
                
                top_10_inst = top_inst.head(10)['Instituição'].tolist()
                sent_inst = df_inst[df_inst['instituicao'].isin(top_10_inst)]
                sent_agg = sent_inst.groupby(['instituicao', 'sentimento']).size().reset_index(name='count')
                
                fig_sent_inst = px.bar(
                    sent_agg,
                    x='instituicao',
                    y='count',
                    color='sentimento',
                    barmode='stack',
                    color_discrete_map=SENTIMENT_COLORS
                )
                fig_sent_inst.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='white'),
                    xaxis=dict(title='Instituição', tickangle=45, gridcolor='rgba(100,100,200,0.1)'),
                    yaxis=dict(title='Quantidade', gridcolor='rgba(100,100,200,0.1)'),
                    legend=dict(title='Sentimento'),
                    height=450
                )
                st.plotly_chart(fig_sent_inst, use_container_width=True)
            
            with col2:
                # Fonte por instituição
                st.markdown("### 📡 Fonte que Mencionou Cada Instituição (Top 10)")
                
                fonte_inst = df_inst[df_inst['instituicao'].isin(top_10_inst)]
                fonte_agg = fonte_inst.groupby(['instituicao', 'fonte']).size().reset_index(name='count')
                
                fig_fonte_inst = px.bar(
                    fonte_agg,
                    x='instituicao',
                    y='count',
                    color='fonte',
                    barmode='stack',
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                fig_fonte_inst.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='white'),
                    xaxis=dict(title='Instituição', tickangle=45, gridcolor='rgba(100,100,200,0.1)'),
                    yaxis=dict(title='Quantidade', gridcolor='rgba(100,100,200,0.1)'),
                    legend=dict(title='Fonte'),
                    height=450
                )
                st.plotly_chart(fig_fonte_inst, use_container_width=True)
            
            # Valores monetários por instituição
            st.markdown("### 💰 Valores Monetários Mencionados por Instituição")
            
            valor_inst = df_inst[df_inst['valor_monetario'] > 0].groupby('instituicao')['valor_monetario'].sum().sort_values(ascending=False).head(15).reset_index()
            valor_inst.columns = ['Instituição', 'Valor Total (R$)']
            
            if not valor_inst.empty:
                fig_valor = px.bar(
                    valor_inst,
                    x='Instituição',
                    y='Valor Total (R$)',
                    color='Valor Total (R$)',
                    color_continuous_scale='Greens'
                )
                fig_valor.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='white'),
                    xaxis=dict(tickangle=45, gridcolor='rgba(100,100,200,0.1)'),
                    yaxis=dict(gridcolor='rgba(100,100,200,0.1)'),
                    coloraxis_showscale=False
                )
                st.plotly_chart(fig_valor, use_container_width=True)
            else:
                st.info("Não há valores monetários associados às instituições nos dados filtrados.")
            
            # Tabela detalhada
            st.markdown("### 📋 Tabela de Instituições")
            inst_summary = df_inst.groupby('instituicao').agg({
                'fonte': lambda x: ', '.join(x.unique()),
                'sentimento': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'N/A',
                'valor_monetario': 'sum'
            }).reset_index()
            inst_summary.columns = ['Instituição', 'Fontes', 'Sentimento Predominante', 'Valor Total (R$)']
            inst_summary['Citações'] = df_inst['instituicao'].value_counts().values[:len(inst_summary)]
            inst_summary = inst_summary.sort_values('Citações', ascending=False)
            
            st.dataframe(inst_summary.head(30), use_container_width=True, height=400)
        else:
            st.warning("Não há dados de instituições disponíveis para os filtros selecionados.")
    
    # ============================================
    # ABA 4: MACRO TEMAS
    # ============================================
    with tab4:
        st.markdown("## 🎯 Análise de Macro Temas")
        st.markdown("---")
        
        # Distribuição de macro temas
        macro_counts = df_filtered['macro_tema'].value_counts().reset_index()
        macro_counts.columns = ['Macro Tema', 'Quantidade']
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Distribuição de Macro Temas")
            
            fig_macro_pie = px.pie(
                macro_counts.head(10),
                values='Quantidade',
                names='Macro Tema',
                hole=0.3,
                color_discrete_sequence=px.colors.sequential.Plasma
            )
            fig_macro_pie.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                height=450
            )
            st.plotly_chart(fig_macro_pie, use_container_width=True)
        
        with col2:
            st.markdown("### 📈 Ranking de Macro Temas")
            
            fig_macro_bar = px.bar(
                macro_counts.head(15),
                x='Quantidade',
                y='Macro Tema',
                orientation='h',
                color='Quantidade',
                color_continuous_scale='Purples'
            )
            fig_macro_bar.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                yaxis=dict(autorange='reversed'),
                height=450,
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_macro_bar, use_container_width=True)
        
        # Macro tema por sentimento
        st.markdown("### 😊 Sentimento por Macro Tema")
        
        macro_sent = df_filtered.groupby(['macro_tema', 'sentimento']).size().reset_index(name='count')
        top_macros = macro_counts.head(10)['Macro Tema'].tolist()
        macro_sent_filtered = macro_sent[macro_sent['macro_tema'].isin(top_macros)]
        
        fig_macro_sent = px.bar(
            macro_sent_filtered,
            x='macro_tema',
            y='count',
            color='sentimento',
            barmode='group',
            color_discrete_map=SENTIMENT_COLORS
        )
        fig_macro_sent.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            xaxis=dict(title='Macro Tema', tickangle=45, gridcolor='rgba(100,100,200,0.1)'),
            yaxis=dict(title='Quantidade', gridcolor='rgba(100,100,200,0.1)'),
            height=450
        )
        st.plotly_chart(fig_macro_sent, use_container_width=True)
        
        # Macro tema por fonte - CORRIGIDO para mostrar TODAS as fontes
        st.markdown("### 📡 Macro Tema por Fonte")
        
        # Agrupar por macro tema e fonte - SEM filtrar fontes
        macro_fonte = df_filtered.groupby(['macro_tema', 'fonte']).size().reset_index(name='count')
        
        # Filtrar apenas os top macro temas, mas mantendo TODAS as fontes
        macro_fonte_filtered = macro_fonte[macro_fonte['macro_tema'].isin(top_macros)]
        
        # Obter todas as fontes únicas
        all_fontes = df_filtered['fonte'].unique().tolist()
        
        # Cores personalizadas para cada fonte (cores que combinam com o tema)
        fonte_colors = {
            'G1 Altamira': '#60a5fa',        # Azul claro
            'Confirma Notícia': '#f472b6',   # Rosa
            'Ascom PMA': '#a78bfa',          # Roxo claro (SECOM Prefeitura)
            'Agência Pará': '#34d399',       # Verde
            'Wilson Soares': '#fbbf24',      # Amarelo
            'comunicacao': '#f87171',        # Vermelho claro
            'Administrador': '#94a3b8',      # Cinza
            'cr2-admin15': '#818cf8',        # Índigo
            'cr2-admin1': '#c084fc',         # Lilás
            'CR2-admin4': '#fb923c',         # Laranja
            'CR2-admin3': '#4ade80',         # Verde claro
            'rafael': '#e879f9'              # Magenta
        }
        
        fig_macro_fonte = px.bar(
            macro_fonte_filtered,
            x='macro_tema',
            y='count',
            color='fonte',
            barmode='stack',
            color_discrete_map=fonte_colors
        )
        fig_macro_fonte.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            xaxis=dict(title='Macro Tema', tickangle=45, gridcolor='rgba(100,100,200,0.1)'),
            yaxis=dict(title='Quantidade', gridcolor='rgba(100,100,200,0.1)'),
            legend=dict(
                title='Fonte',
                orientation='v',
                yanchor='top',
                y=1,
                xanchor='left',
                x=1.02
            ),
            height=500
        )
        st.plotly_chart(fig_macro_fonte, use_container_width=True)
        
        # Mostrar resumo das fontes identificadas
        st.markdown("#### 📋 Fontes Identificadas nos Dados")
        fonte_resumo = df_filtered['fonte'].value_counts().reset_index()
        fonte_resumo.columns = ['Fonte', 'Total de Matérias']
        st.dataframe(fonte_resumo, use_container_width=True, height=200)
        
        # Evolução temporal dos macro temas
        st.markdown("### 📅 Evolução Temporal dos Principais Macro Temas")
        
        macro_time = df_filtered[df_filtered['macro_tema'].isin(top_macros[:5])]
        macro_time_agg = macro_time.groupby(['mes_ano', 'macro_tema']).size().reset_index(name='count')
        
        fig_macro_time = px.line(
            macro_time_agg,
            x='mes_ano',
            y='count',
            color='macro_tema',
            markers=True,
            color_discrete_sequence=px.colors.qualitative.Vivid
        )
        fig_macro_time.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            xaxis=dict(title='Mês/Ano', gridcolor='rgba(100,100,200,0.1)'),
            yaxis=dict(title='Quantidade', gridcolor='rgba(100,100,200,0.1)'),
            legend=dict(title='Macro Tema', orientation='h', y=-0.2),
            height=450
        )
        st.plotly_chart(fig_macro_time, use_container_width=True)
    
    # ============================================
    # ABA 5: MICRO TEMAS
    # ============================================
    with tab5:
        st.markdown("## 🔬 Análise de Micro Temas")
        st.markdown("---")
        
        # Coletar todos os micro temas
        all_micro = get_all_micro_temas(df_filtered)
        micro_counts = all_micro.value_counts().reset_index()
        micro_counts.columns = ['Micro Tema', 'Quantidade']
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Top 20 Micro Temas")
            
            fig_micro_bar = px.bar(
                micro_counts.head(20),
                x='Quantidade',
                y='Micro Tema',
                orientation='h',
                color='Quantidade',
                color_continuous_scale='Viridis'
            )
            fig_micro_bar.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                yaxis=dict(autorange='reversed'),
                height=600,
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_micro_bar, use_container_width=True)
        
        with col2:
            st.markdown("### 🥧 Distribuição Proporcional")
            
            fig_micro_pie = px.pie(
                micro_counts.head(15),
                values='Quantidade',
                names='Micro Tema',
                hole=0.4,
                color_discrete_sequence=px.colors.sequential.Turbo
            )
            fig_micro_pie.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                height=600,
                showlegend=True,
                legend=dict(font=dict(size=10))
            )
            st.plotly_chart(fig_micro_pie, use_container_width=True)
        
        # Treemap de micro temas
        st.markdown("### 🗺️ Treemap de Micro Temas")
        
        fig_treemap = px.treemap(
            micro_counts.head(30),
            path=['Micro Tema'],
            values='Quantidade',
            color='Quantidade',
            color_continuous_scale='Blues'
        )
        fig_treemap.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            height=500
        )
        st.plotly_chart(fig_treemap, use_container_width=True)
        
        # Relação micro tema x macro tema
        st.markdown("### 🔗 Relação Micro Tema × Macro Tema")
        
        # Criar dados de relacionamento
        micro_macro_data = []
        for col in ['micro_tema1', 'micro_tema2', 'micro_tema3']:
            if col in df_filtered.columns:
                temp = df_filtered[[col, 'macro_tema']].dropna()
                temp.columns = ['micro_tema', 'macro_tema']
                micro_macro_data.append(temp)
        
        if micro_macro_data:
            df_micro_macro = pd.concat(micro_macro_data)
            relation = df_micro_macro.groupby(['macro_tema', 'micro_tema']).size().reset_index(name='count')
            
            # Top combinações
            top_combos = relation.nlargest(20, 'count')
            
            # Aumentar número de combinações para melhor visualização
            top_combos = relation.nlargest(40, 'count')
            
            fig_sunburst = px.sunburst(
                top_combos,
                path=['macro_tema', 'micro_tema'],
                values='count',
                color='count',
                color_continuous_scale='Purples'
            )
            fig_sunburst.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white', size=14),
                height=850,  # Altura aumentada para melhor visualização
                margin=dict(t=30, l=30, r=30, b=30)
            )
            fig_sunburst.update_traces(
                textfont=dict(size=13),  # Fonte maior para legibilidade
                insidetextorientation='radial'
            )
            st.plotly_chart(fig_sunburst, use_container_width=True)
        
        # Micro temas por fonte
        st.markdown("### 📡 Micro Temas por Fonte")
        
        micro_fonte_data = []
        for col in ['micro_tema1', 'micro_tema2', 'micro_tema3']:
            if col in df_filtered.columns:
                temp = df_filtered[[col, 'fonte']].dropna()
                temp.columns = ['micro_tema', 'fonte']
                micro_fonte_data.append(temp)
        
        if micro_fonte_data:
            df_micro_fonte = pd.concat(micro_fonte_data)
            top_10_micro = micro_counts.head(10)['Micro Tema'].tolist()
            df_micro_fonte_filtered = df_micro_fonte[df_micro_fonte['micro_tema'].isin(top_10_micro)]
            micro_fonte_agg = df_micro_fonte_filtered.groupby(['micro_tema', 'fonte']).size().reset_index(name='count')
            
            fig_micro_fonte = px.bar(
                micro_fonte_agg,
                x='micro_tema',
                y='count',
                color='fonte',
                barmode='group',
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig_micro_fonte.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                xaxis=dict(title='Micro Tema', tickangle=45, gridcolor='rgba(100,100,200,0.1)'),
                yaxis=dict(title='Quantidade', gridcolor='rgba(100,100,200,0.1)'),
                height=450
            )
            st.plotly_chart(fig_micro_fonte, use_container_width=True)
        
        # Tabela resumo
        st.markdown("### 📋 Resumo de Micro Temas")
        st.dataframe(micro_counts.head(30), use_container_width=True, height=400)

else:
    st.error("❌ Não foi possível carregar os dados. Verifique se o arquivo CSV existe.")

# ============================================
# RODAPÉ
# ============================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #64748b; padding: 20px;">
    <p>📰 <strong>Altamira News Analytics</strong> | Dashboard de Inteligência de Dados</p>
    <p style="font-size: 0.8rem;">Desenvolvido com Streamlit & Plotly | Dados atualizados em tempo real</p>
</div>
""", unsafe_allow_html=True)
