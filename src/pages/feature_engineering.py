import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
# 移除LASSO相关导入
# from sklearn.linear_model import Lasso, LassoCV
from sklearn.feature_selection import mutual_info_classif, f_classif
from scipy.stats import spearmanr
from src.components.plots import (
    create_feature_importance_plot,
    create_correlation_heatmap
)

def render():
    """渲染特征工程页面"""
    st.header("特征工程")
    
    if st.session_state.processed_data is not None:
        # 选择特征选择方法
        method = st.selectbox(
            "选择特征选择方法",
            ["相关系数分析", "互信息法", "方差分析(ANOVA)"]
        )
        
        # 获取特征和目标变量
        X = st.session_state.processed_data.drop(columns=[st.session_state.target_column])
        y = st.session_state.processed_data[st.session_state.target_column]
        
        if method == "相关系数分析":
            render_correlation_analysis(X, y)
        elif method == "互信息法":
            render_mutual_info_analysis(X, y)
        else:  # 方差分析
            render_anova_analysis(X, y)
    else:
        st.warning("请先完成数据处理！")

def render_correlation_analysis(X, y):
    """相关系数分析"""
    st.subheader("相关系数分析")
    
    # 检查是否有数值型特征
    numeric_features = X.select_dtypes(include=['number']).columns.tolist()
    if len(numeric_features) == 0:
        st.warning("数据集中没有数值型特征，无法进行相关性分析")
        return
    
    # 检查目标变量是否为数值型
    if not pd.api.types.is_numeric_dtype(y):
        st.warning("目标变量不是数值型，无法进行相关性分析")
        return
    
    # 提示用户有关非数值列的信息
    non_numeric_cols = [col for col in X.columns if col not in numeric_features]
    if non_numeric_cols:
        st.info(f"以下非数值型特征将被排除在相关性分析之外: {', '.join(non_numeric_cols)}")
    
    # 创建两列布局
    col1, col2 = st.columns([2, 1])  # 2:1 的宽度比
    
    with col1:
        # 参数设置
        correlation_method = st.selectbox(
            "选择相关系数计算方法",
            ["Pearson", "Spearman"],
            help="Pearson适用于线性关系，Spearman适用于非线性单调关系"
        )
        
        threshold = st.slider(
            "选择相关系数阈值",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="只保留相关系数绝对值大于阈值的特征"
        )
        
        # 使用FeatureSelector进行相关性分析
        selected_features = st.session_state.feature_selector.analyze_correlations(
            X, y,
            method=correlation_method.lower(),
            threshold=threshold
        )
        
        # 获取相关性分析结果
        if 'correlation_results' in st.session_state.feature_selector.__dict__ and st.session_state.feature_selector.correlation_results:
            correlations = st.session_state.feature_selector.correlation_results.get('feature_target_corr', {})
            corr_matrix = st.session_state.feature_selector.correlation_results.get('feature_matrix', pd.DataFrame())
            
            if correlations:
                # 创建相关系数条形图
                corr_df = pd.DataFrame({
                    '特征': list(correlations.keys()),
                    '相关系数': list(correlations.values())
                }).sort_values('相关系数', ascending=True)
                
                st.subheader("特征与目标变量的相关性")
                fig1 = create_correlation_bar_plot(corr_df, get_plot_settings("corr_bar"))
                st.plotly_chart(fig1, use_container_width=True)
            else:
                st.warning("没有找到有效的相关性结果")
            
            # 创建特征间相关性热力图
            if not corr_matrix.empty:
                st.subheader("特征相关性热力图")
                fig2 = create_correlation_heatmap(corr_matrix, get_plot_settings("corr_heatmap"))
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.warning("没有足够的数值型特征来创建相关性热力图")
        else:
            st.warning("相关性分析没有产生有效结果")
    
    with col2:
        st.subheader("图形设置")
        st.write(f"### 选中的特征 ({len(selected_features)}个)")
        st.write(selected_features)

def create_correlation_bar_plot(corr_df, settings):
    """创建相关系数条形图"""
    fig = px.bar(
        corr_df,
        x='相关系数',
        y='特征',
        orientation='h',
        title="特征与目标变量的相关性分析"
    )
    
    fig.update_layout(
        width=settings['width'],
        height=max(400, len(corr_df) * 20),
        showlegend=False,
        title_x=0.5,
        title_font_size=settings['title_size'],
        xaxis_title_font_size=settings['axis_title_size'],
        yaxis_title_font_size=settings['axis_title_size'],
        template=settings['template'],
        plot_bgcolor='white' if settings['template'] == 'plotly_white' else None,
        xaxis=dict(showgrid=settings['show_grid']),
        yaxis=dict(showgrid=settings['show_grid'])
    )
    
    return fig

def create_correlation_heatmap(corr_matrix, settings):
    """创建相关性热力图"""
    # 科研常用配色方案
    colorscales = {
        "RdBu": "RdBu",  # 红蓝配色
        "Spectral": "Spectral",  # 光谱配色
        "RdYlBu": "RdYlBu",  # 红黄蓝配色
        "Viridis": "Viridis",  # 默认配色
        "Plasma": "Plasma",
        "BrBG": "BrBG",  # 棕绿配色
        "PiYG": "PiYG",  # 粉绿配色
        "PRGn": "PRGn",  # 紫绿配色
        "RdGy": "RdGy",  # 红灰配色
        "Diverging": "RdYlBu_r"  # 发散配色
    }
    
    colorscale = settings.get('colorscale', 'RdBu')
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale=colorscales[colorscale],
        zmin=-1,
        zmax=1
    ))
    
    fig.update_layout(
        title="特征相关性热力图",
        width=settings['width'],
        height=settings['height'],
        title_x=0.5,
        title_font_size=settings['title_size'],
        template=settings['template'],
        xaxis=dict(
            tickangle=45,
            showgrid=settings['show_grid']
        ),
        yaxis=dict(
            showgrid=settings['show_grid']
        )
    )
    
    # 添加相关系数值标注
    if settings.get('show_values', False):
        for i in range(len(corr_matrix.columns)):
            for j in range(len(corr_matrix.index)):
                fig.add_annotation(
                    x=i,
                    y=j,
                    text=f"{corr_matrix.iloc[i, j]:.2f}",
                    showarrow=False,
                    font=dict(size=8, color='black' if abs(corr_matrix.iloc[i, j]) < 0.5 else 'white')
                )
    
    return fig

# LASSO回归分析函数已移除

def render_mutual_info_analysis(X, y):
    """互信息分析"""
    st.subheader("互信息分析")
    
    # 参数设置
    n_neighbors = st.slider(
        "邻居数量",
        min_value=3,
        max_value=10,
        value=3,
        step=1,
        help="计算互信息时的邻居数量，较大的值会导致计算时间增加"
    )
    
    # 使用FeatureSelector进行互信息分析
    selected_features = st.session_state.feature_selector.analyze_mutual_info(
        X, y, n_neighbors=n_neighbors
    )
    
    # 获取互信息分数
    mi_scores = st.session_state.feature_selector.mutual_info_results
    
    # 创建数据框并排序
    mi_df = pd.DataFrame({
        '特征': list(mi_scores.keys()),
        '互信息分数': list(mi_scores.values())
    }).sort_values('互信息分数', ascending=True)
    
    # 创建条形图
    fig = px.bar(
        mi_df,
        x='互信息分数',
        y='特征',
        orientation='h',
        title="特征与目标变量的互信息分析"
    )
    
    # 更新图形布局
    settings = get_plot_settings("mi")
    fig.update_layout(
        width=settings['width'],
        height=max(400, len(mi_df) * 20),
        showlegend=False,
        title_x=0.5,
        title_font_size=settings['title_size'],
        xaxis_title_font_size=settings['axis_title_size'],
        yaxis_title_font_size=settings['axis_title_size'],
        template=settings['template'],
        plot_bgcolor='white' if settings['template'] == 'plotly_white' else None,
        xaxis=dict(showgrid=settings['show_grid']),
        yaxis=dict(showgrid=settings['show_grid'])
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # 显示选中的特征
    st.write(f"### 选中的特征 ({len(selected_features)}个)")
    st.write(selected_features)

def render_anova_analysis(X, y):
    """方差分析"""
    st.subheader("方差分析(ANOVA)")
    
    # 参数设置
    threshold = st.slider(
        "选择F值阈值",
        min_value=0.0,
        max_value=10.0,
        value=3.0,
        step=0.1,
        help="只保留F值大于阈值的特征"
    )
    
    # 计算F值
    f_scores, p_values = f_classif(X, y)
    
    # 创建F值条形图
    f_df = pd.DataFrame({
        '特征': X.columns,
        'F值': f_scores,
        'p值': p_values
    }).sort_values('F值', ascending=True)
    
    fig = px.bar(
        f_df,
        x='F值',
        y='特征',
        orientation='h',
        title="ANOVA F值分析"
    )
    
    fig.update_layout(
        height=max(400, len(f_scores) * 20),
        showlegend=False,
        title_x=0.5
    )
    
    st.plotly_chart(fig)
    
    # 选择特征
    selected_features = X.columns[f_scores > threshold].tolist()
    st.write(f"### 选中的特征 ({len(selected_features)}个)")
    st.write(selected_features)
    
    # 显示详细结果
    st.write("### 详细统计结果")
    st.dataframe(f_df)

def render_feature_transformation():
    """渲染特征转换部分"""
    st.subheader("特征转换")
    
    # 选择要转换的特征
    features = st.multiselect(
        "选择要转换的特征",
        st.session_state.processed_data.select_dtypes(include=['float64', 'int64']).columns
    )
    
    if features:
        transform_method = st.selectbox(
            "选择转换方法",
            ["对数变换", "多项式特征", "分箱"]
        )
        
        if transform_method == "对数变换":
            if st.button("执行对数变换"):
                try:
                    transformed_data = st.session_state.feature_selector.log_transform(
                        st.session_state.processed_data,
                        features
                    )
                    st.session_state.processed_data = transformed_data
                    st.success("特征转换完成！")
                except Exception as e:
                    st.error(f"转换失败: {str(e)}")
        
        elif transform_method == "多项式特征":
            degree = st.slider("选择多项式度数", 2, 5, 2)
            if st.button("生成多项式特征"):
                try:
                    transformed_data = st.session_state.feature_selector.polynomial_features(
                        st.session_state.processed_data,
                        features,
                        degree=degree
                    )
                    st.session_state.processed_data = transformed_data
                    st.success("特征转换完成！")
                except Exception as e:
                    st.error(f"转换失败: {str(e)}")
        
        elif transform_method == "分箱":
            n_bins = st.slider("选择分箱数量", 2, 10, 5)
            if st.button("执行分箱"):
                try:
                    transformed_data = st.session_state.feature_selector.binning(
                        st.session_state.processed_data,
                        features,
                        n_bins=n_bins
                    )
                    st.session_state.processed_data = transformed_data
                    st.success("特征转换完成！")
                except Exception as e:
                    st.error(f"转换失败: {str(e)}")

def render_feature_creation():
    """渲染特征创建部分"""
    st.subheader("特征创建")
    
    # 选择要组合的特征
    features = st.multiselect(
        "选择要组合的特征",
        st.session_state.processed_data.columns,
        key="feature_creation"
    )
    
    if len(features) >= 2:
        operation = st.selectbox(
            "选择特征组合方式",
            ["加法", "乘法", "除法", "减法"]
        )
        
        new_feature_name = st.text_input("新特征名称")
        
        if st.button("创建新特征"):
            try:
                new_data = st.session_state.feature_selector.create_feature(
                    st.session_state.processed_data,
                    features,
                    operation,
                    new_feature_name
                )
                st.session_state.processed_data = new_data
                st.success("新特征创建成功！")
            except Exception as e:
                st.error(f"特征创建失败: {str(e)}")

def display_selection_results(selected_features):
    """显示特征选择结果"""
    if selected_features:
        st.success(f"已选择 {len(selected_features)} 个特征")
        st.write("选中的特征：", selected_features)
        
        # 更新处理后的数据
        st.session_state.processed_data = st.session_state.processed_data[
            selected_features + [st.session_state.target_column]
        ]
        
        # 显示特征重要性图
        if hasattr(st.session_state.feature_selector, 'feature_importance_'):
            fig = create_feature_importance_plot(
                st.session_state.feature_selector.feature_importance_,
                selected_features
            )
            st.plotly_chart(fig)

def get_plot_settings(prefix="plot"):
    """获取图形设置"""
    with st.expander("图形设置"):
        col1, col2 = st.columns(2)
        
        with col1:
            settings = {
                'width': st.slider(
                    "图形宽度",
                    400, 1200, 800,
                    key=f"{prefix}_width_slider"
                ),
                'height': st.slider(
                    "图形高度",
                    300, 800, 500,
                    key=f"{prefix}_height_slider"
                ),
                'title_size': st.slider(
                    "标题字体大小",
                    10, 30, 20,
                    key=f"{prefix}_title_size_slider"
                ),
                'axis_title_size': st.slider(
                    "坐标轴标题字体大小",
                    8, 20, 12,
                    key=f"{prefix}_axis_title_size_slider"
                )
            }
        
        with col2:
            settings.update({
                'show_grid': st.checkbox(
                    "显示网格",
                    True,
                    key=f"{prefix}_show_grid_checkbox"
                ),
                'template': st.selectbox(
                    "图形主题",
                    ["plotly", "plotly_white", "plotly_dark", "ggplot2", "seaborn"],
                    key=f"{prefix}_template_select"
                )
            })
            
            # 为热力图添加特殊设置
            if "heatmap" in prefix:
                settings.update({
                    'colorscale': st.selectbox(
                        "配色方案",
                        ["RdBu", "Spectral", "RdYlBu", "Viridis", "Plasma", 
                         "BrBG", "PiYG", "PRGn", "RdGy", "Diverging"],
                        key=f"{prefix}_colorscale_select"
                    ),
                    'show_values': st.checkbox(
                        "显示相关系数值",
                        False,
                        key=f"{prefix}_show_values_checkbox"
                    )
                })
    
    return settings