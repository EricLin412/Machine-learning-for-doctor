import streamlit as st
import pandas as pd
import numpy as np
from src.components.plots import create_distribution_plot

def render():
    """渲染数据处理页面"""
    st.header("数据处理")
    
    if st.session_state.data is not None:
        # 数据处理选项
        col1, col2 = st.columns(2)
        
        with col1:
            if st.checkbox("显示缺失值信息"):
                missing_data = st.session_state.data.isnull().sum()
                st.write(missing_data[missing_data > 0])
        
        with col2:
            if st.checkbox("数据分布可视化"):
                # 选择要可视化的列
                numeric_columns = st.session_state.data.select_dtypes(
                    include=['float64', 'int64']
                ).columns
                selected_column = st.selectbox("选择要可视化的列", numeric_columns)
                
                # 图形类型选择
                plot_type = st.selectbox(
                    "选择图形类型",
                    ["直方图", "密度图"]
                )
                
                # 图形设置
                plot_settings = get_plot_settings()
                
                # 创建并显示图形
                fig = create_distribution_plot(
                    st.session_state.data[selected_column],
                    plot_type,
                    plot_settings
                )
                st.plotly_chart(fig)
        
        # 数据处理设置
        st.subheader("数据处理设置")
        
        # 目标变量选择
        target_column = st.selectbox(
            "选择目标变量",
            st.session_state.data.columns,
            help="目标变量将不会被标准化处理"
        )
        st.session_state.target_column = target_column
        
        # 获取除目标变量外的特征列
        feature_columns = [col for col in st.session_state.data.columns if col != target_column]
        
        process_settings = {
            'target_column': target_column,  # 传入目标变量
            'scaling_method': st.selectbox(
                "选择数据标准化方法",
                ["不处理", "standard", "minmax", "robust"]
            ),
            'impute_strategy': st.selectbox(
                "选择缺失值处理方法",
                ["不处理", "mean", "median", "most_frequent"]
            )
        }
        
        if st.button("执行数据处理"):
            try:
                processed_data = st.session_state.data_processor.process_data(
                    st.session_state.data,
                    **process_settings
                )
                st.session_state.processed_data = processed_data
                st.success("数据处理完成！")
                st.write("处理后的数据预览：")
                st.dataframe(processed_data.head())
                
                # 更新处理状态
                st.session_state.data_processed = True
                
            except Exception as e:
                st.error(f"处理出错: {str(e)}")
    else:
        st.warning("请先上传数据！")

def get_plot_settings():
    """获取图形设置"""
    with st.expander("图形设置"):
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            settings = {
                'color_theme': st.selectbox(
                    "选择颜色主题",
                    ["Viridis", "Plasma", "Inferno", "Magma", "Cividis"]
                ),
                'opacity': st.slider("透明度", 0.1, 1.0, 0.7)
            }
        
        with col_b:
            settings.update({
                'plot_width': st.slider("图形宽度", 400, 1200, 800),
                'plot_height': st.slider("图形高度", 300, 800, 500)
            })
        
        with col_c:
            settings.update({
                'n_bins': st.number_input("区间数量", 5, 100, 30),
                'show_grid': st.checkbox("显示网格", True)
            })
    
    return settings 