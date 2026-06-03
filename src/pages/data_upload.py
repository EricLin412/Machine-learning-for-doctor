import streamlit as st
import pandas as pd

def render():
    """渲染数据上传页面"""
    st.header("数据上传")
    uploaded_file = st.file_uploader("上传数据文件", type=['csv', 'xlsx'])
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            st.session_state.data = df
            st.success("数据上传成功！")
            
            # 显示数据基本信息
            st.subheader("数据预览")
            st.dataframe(df.head())
            
            if st.checkbox("显示数据基本统计信息"):
                st.write(df.describe())
            
        except Exception as e:
            st.error(f"数据上传错误: {str(e)}") 