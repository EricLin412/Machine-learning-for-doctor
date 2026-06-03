import streamlit as st
import pandas as pd
import numpy as np
from src.components.plots import create_feature_importance_plot

def render():
    """渲染特征选择页面"""
    st.header("特征选择")
    
    # 首先检查是否有数据
    if 'processed_data' not in st.session_state or st.session_state.processed_data is None:
        st.warning("请先在'数据处理'标签页中完成数据预处理！")
        return
    
    # 确保数据已经处理
    if hasattr(st.session_state, 'processed_data') and st.session_state.processed_data is not None:
        # 特征和目标变量选择
        target_column = st.selectbox(
            "选择目标变量", 
            st.session_state.processed_data.columns,
            key="feature_selection_target"
        )

        # 添加复选框来控制是否显示所有特征
        show_all_features = st.checkbox("显示所有特征", value=False)

        # 获取除目标变量外的所有特征
        available_features = [col for col in st.session_state.processed_data.columns if col != target_column]

        # 根据复选框状态设置默认选择的特征
        default_features = available_features if show_all_features else []

        feature_columns = st.multiselect(
            "选择特征变量",
            available_features,
            default=default_features
        )
        
        # 目标变量二分类转换
        if feature_columns:  # 只有在选择了特征后才显示后续选项
            st.subheader("目标变量处理")
            col1, col2 = st.columns(2)
            
            with col1:
                binary_method = st.selectbox(
                    "选择二分类转换方法",
                    ["median", "mean", "custom"],
                    help="median: 以中位数为阈值, mean: 以均值为阈值, custom: 自定义阈值"
                )
                
                if binary_method == "custom":
                    custom_threshold = st.number_input(
                        "输入自定义阈值",
                        value=float(st.session_state.processed_data[target_column].mean()),
                        step=0.1
                    )
                    y = st.session_state.data_processor.convert_to_binary(
                        st.session_state.processed_data[target_column], 
                        method=custom_threshold
                    )
                else:
                    y = st.session_state.data_processor.convert_to_binary(
                        st.session_state.processed_data[target_column], 
                        method=binary_method
                    )
            
            with col2:
                if y is not None:
                    st.write("目标变量分布：")
                    positive_ratio = y.mean()
                    st.write(f"正样本比例: {positive_ratio:.2%}")
                    st.write(f"负样本比例: {(1-positive_ratio):.2%}")
            
            # 保存特征选择结果
            if st.button("确认特征选择"):
                if feature_columns:
                    # 仅保留选择的特征
                    st.session_state.X = st.session_state.processed_data[feature_columns].copy()
                    st.session_state.y = y
                    st.session_state.feature_columns = feature_columns
                    st.session_state.target_column = target_column
                    
                    # 显示选择结果
                    st.success(f"特征选择已完成！已选择 {len(feature_columns)} 个特征进行建模")
                    
                    # 以表格形式显示选择的特征
                    selected_features_df = pd.DataFrame({
                        "选择的特征": feature_columns,
                        "数据类型": [st.session_state.X[col].dtype for col in feature_columns]
                    })
                    st.write("选择的特征详情：")
                    st.dataframe(selected_features_df)
                    
                    st.write(f"数据形状: {st.session_state.X.shape} (样本数 × 特征数)")
                    
                    # 显示数据预览
                    st.subheader("数据预览")
                    preview_data = pd.concat([st.session_state.X, pd.Series(y, name=target_column)], axis=1)
                    st.dataframe(preview_data.head())
                    
                    # 添加清晰的下一步指引
                    st.info("特征选择已完成，请前往'模型训练'页面进行模型训练")
                else:
                    st.warning("请至少选择一个特征！")
    else:
        st.warning("请先完成数据预处理！") 