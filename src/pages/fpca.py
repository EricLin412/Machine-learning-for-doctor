import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import sys
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri, numpy2ri
from rpy2.robjects.conversion import Converter, localconverter
from rpy2.robjects.packages import importr
from rpy2.robjects.vectors import ListVector, FloatVector, IntVector, StrVector
import traceback

# 添加安全解码函数
def safe_decode(byte_str, encodings=None):
    """尝试使用多种编码解码字节字符串"""
    if encodings is None:
        # 尝试的编码顺序
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin1', 'iso-8859-1', 'ascii']
    
    if not isinstance(byte_str, bytes):
        return str(byte_str)
    
    for encoding in encodings:
        try:
            return byte_str.decode(encoding)
        except UnicodeDecodeError:
            continue
    
    # 如果所有编码都失败，使用替换错误策略
    return byte_str.decode('utf-8', errors='replace')

# 安全提取R错误信息的函数
def extract_r_error(error_value):
    """安全地提取R错误信息，处理各种编码问题"""
    error_message = ""
    
    try:
        if hasattr(error_value, 'dtype') and (error_value.dtype.type is np.str_ or error_value.dtype.type is np.bytes_):
            # 处理字符串数组
            error_parts = []
            for item in error_value:
                if isinstance(item, bytes):
                    error_parts.append(safe_decode(item))
                else:
                    error_parts.append(str(item))
            error_message = ' '.join(error_parts)
        elif isinstance(error_value, np.ndarray) and error_value.size > 0:
            # 处理可能是字节的数组
            if error_value.dtype == np.dtype('O'):
                # 对象数组，每项单独处理
                error_parts = []
                for item in error_value.flat:
                    if isinstance(item, bytes):
                        error_parts.append(safe_decode(item))
                    else:
                        error_parts.append(str(item))
                error_message = ' '.join(error_parts)
            else:
                # 其他数组类型
                error_message = str(error_value)
        elif isinstance(error_value, bytes):
            # 直接字节字符串
            error_message = safe_decode(error_value)
        else:
            # 其他类型
            error_message = str(error_value)
    except Exception as e:
        error_message = f"[无法解析错误消息: {str(e)}]"
    
    return error_message

# 激活pandas和numpy转换器
pandas2ri.activate()
numpy2ri.activate()

# 创建处理字符串编码的转换器
def get_converter():
    """创建一个处理字符串编码的转换器"""
    # 获取基本转换器
    converter = ro.default_converter + pandas2ri.converter + numpy2ri.converter
    
    # 添加字符串处理
    def str_py2r(obj):
        """Python字符串到R字符串的安全转换"""
        if isinstance(obj, str):
            return ro.vectors.StrVector([obj])
        return obj
    
    def str_r2py(obj):
        """R字符串到Python字符串的安全转换"""
        if isinstance(obj, ro.vectors.StrVector):
            result = []
            for item in obj:
                if isinstance(item, bytes):
                    result.append(safe_decode(item))
                else:
                    result.append(str(item))
            return result
        return obj
    
    # 创建自定义转换器
    string_converter = Converter('string-aware conversion')
    string_converter.py2rpy.register(str, str_py2r)
    string_converter.rpy2py.register(ro.vectors.StrVector, str_r2py)
    
    # 返回组合转换器
    return converter + string_converter

# 设置R的编码和区域设置
def setup_r_encoding():
    """设置R的编码和区域设置"""
    try:
        # 设置R的区域和编码
        ro.r('''
        Sys.setlocale("LC_ALL", "en_US.UTF-8")
        Sys.setenv(LANG = "en_US.UTF-8")
        options(encoding = "UTF-8")
        ''')
        
        # 设置R的警告处理
        ro.r('''
        options(warn = 1)  # 显示警告但不中断执行
        ''')
    except Exception as e:
        st.warning(f"设置R编码时发生警告: {str(e)}，但将继续执行")

# 安全执行R代码的函数
def safe_r_exec(r_code, debug=False):
    """安全执行R代码，处理可能的编码错误"""
    try:
        # 使用带编码转换器的上下文执行R代码
        with localconverter(get_converter()):
            result = ro.r(r_code)
        return result
    except Exception as e:
        error_msg = extract_r_error(e)
        if debug:
            st.error(f"执行R代码时出错: {error_msg}")
            st.code(r_code, language="r")
        raise RuntimeError(f"R代码执行错误: {error_msg}")

# 在代码开始时调用这个函数
setup_r_encoding()

# 修改导入R包的代码，添加异常处理
try:
    with localconverter(get_converter()):
        base = importr('base')
        # 使用tryCatch动态加载fdapace
        r_load_fdapace = """
        tryCatch({
            library(fdapace)
            print("fdapace包加载成功")
        }, error = function(e) {
            print(paste("无法加载fdapace包:", e$message))
            print("尝试安装fdapace包...")
            install.packages("fdapace", repos="https://cloud.r-project.org")
            library(fdapace)
        })
        """
        safe_r_exec(r_load_fdapace)
        try:
            fdapace = importr('fdapace')
        except Exception as e:
            st.error(f"加载fdapace包失败: {str(e)}")
            st.error("请确保已安装R和fdapace包")
except Exception as e:
    st.error(f"初始化R环境时出错: {str(e)}")
    traceback.print_exc()

# 辅助函数: 从不同类型的R结果对象中安全提取数据
def safe_extract_from_r_result(r_result, debug=False):
    """
    安全地从R结果对象中提取数据，处理不同的返回类型。
    
    参数:
        r_result: R返回的结果对象
        debug: 是否打印调试信息
    
    返回:
        dict: 包含提取的数组
    """
    try:
        if debug:
            st.info(f"结果类型: {type(r_result)}")
            # 显示所有属性
            st.info(f"对象属性: {dir(r_result)[:20]}...")
        
        result_data = {}
        
        # 如果是R对象且有rx2方法
        if hasattr(r_result, 'rx2'):
            if debug:
                st.info("使用rx2方法访问R对象")
            
            # 尝试获取所有键
            try:
                if hasattr(r_result, 'names'):
                    names = list(r_result.names) if r_result.names is not None else []
                    if debug:
                        st.info(f"R对象键名: {names}")
            except Exception as e:
                if debug:
                    st.warning(f"获取R对象键名出错: {str(e)}")
                names = []
            
            # 尝试所有可能的键
            possible_keys = ['lambda', 'phi', 'mu', 'xiEst', 'workGrid']
            for key in possible_keys:
                try:
                    result_data[key] = np.asarray(r_result.rx2(key))
                    if debug:
                        st.info(f"成功提取'{key}', 形状: {result_data[key].shape if hasattr(result_data[key], 'shape') else '标量'}")
                except Exception as e:
                    if debug:
                        st.warning(f"无法使用rx2获取'{key}': {str(e)}")
                    result_data[key] = np.array([])
        
        # 如果是类字典对象
        elif hasattr(r_result, 'items'):
            if debug:
                st.info("将类字典对象转换为Python字典")
            
            try:
                result_dict = dict(r_result.items())
                
                if debug and result_dict:
                    st.info(f"可用键: {list(result_dict.keys())}")
                    
                    # 显示每个值的类型
                    for k, v in result_dict.items():
                        st.info(f"键'{k}'的值类型: {type(v)}")
                
                # 安全提取值
                result_data = {
                    'lambda': np.asarray(result_dict['lambda']) if 'lambda' in result_dict else np.array([]),
                    'phi': np.asarray(result_dict['phi']) if 'phi' in result_dict else np.array([]),
                    'mu': np.asarray(result_dict['mu']) if 'mu' in result_dict else np.array([]),
                    'xiEst': np.asarray(result_dict['xiEst']) if 'xiEst' in result_dict else np.array([]),
                    'workGrid': np.asarray(result_dict['workGrid']) if 'workGrid' in result_dict else np.array([])
                }
                
                # 显示提取结果
                if debug:
                    for k, v in result_data.items():
                        if v.size > 0:
                            st.info(f"成功提取'{k}', 形状: {v.shape if hasattr(v, 'shape') else '标量'}")
            except Exception as e:
                if debug:
                    st.error(f"处理类字典对象时出错: {str(e)}")
                # 尝试使用常规方法
                result_data = {key: np.array([]) for key in ['lambda', 'phi', 'mu', 'xiEst', 'workGrid']}
        
        # 如果支持索引访问
        elif hasattr(r_result, '__getitem__'):
            if debug:
                st.info("使用索引访问对象")
                # 尝试显示长度和键
                try:
                    if hasattr(r_result, '__len__'):
                        st.info(f"对象长度: {len(r_result)}")
                    if hasattr(r_result, 'keys'):
                        st.info(f"对象键: {list(r_result.keys())}")
                except Exception as e:
                    st.warning(f"获取对象信息出错: {str(e)}")
            
            # 尝试获取键
            possible_keys = ['lambda', 'phi', 'mu', 'xiEst', 'workGrid']
            for key in possible_keys:
                try:
                    if hasattr(r_result, '__contains__') and key in r_result:
                        result_data[key] = np.asarray(r_result[key])
                        if debug:
                            st.info(f"成功用索引提取'{key}', 形状: {result_data[key].shape if hasattr(result_data[key], 'shape') else '标量'}")
                    else:
                        # 尝试直接索引
                        try:
                            result_data[key] = np.asarray(r_result[key])
                            if debug:
                                st.info(f"成功直接索引提取'{key}'")
                        except:
                            result_data[key] = np.array([])
                            if debug:
                                st.warning(f"未找到键'{key}'")
                except Exception as e:
                    if debug:
                        st.warning(f"无法通过索引获取'{key}': {str(e)}")
                    result_data[key] = np.array([])
            
            # 如果所有键都为空，尝试按位置访问
            if all(v.size == 0 for v in result_data.values()):
                try:
                    keys = ['lambda', 'phi', 'mu', 'xiEst', 'workGrid']
                    for i, key in enumerate(keys):
                        if i < len(r_result):
                            result_data[key] = np.asarray(r_result[i])
                            if debug:
                                st.info(f"通过位置{i}提取'{key}'")
                except Exception as e:
                    if debug:
                        st.warning(f"按位置访问出错: {str(e)}")
        
        else:
            if debug:
                st.error(f"无法识别的结果类型: {type(r_result)}")
                st.error(f"对象详情: {str(r_result)[:200]}")
            return {
                'lambda': np.array([]),
                'phi': np.array([]),
                'mu': np.array([]),
                'xiEst': np.array([]),
                'workGrid': np.array([])
            }
        
        # 确保维度正确
        for key in ['phi', 'xiEst']:
            if key in result_data and result_data[key].size > 0:
                if result_data[key].ndim == 1:
                    result_data[key] = result_data[key].reshape(-1, 1)
                    if debug:
                        st.info(f"调整'{key}'维度为: {result_data[key].shape}")
        
        return result_data
    
    except Exception as e:
        st.error(f"提取R结果时出错: {str(e)}")
        import traceback
        st.error(f"详细错误: {traceback.format_exc()}")
        return {
            'lambda': np.array([]),
            'phi': np.array([]),
            'mu': np.array([]),
            'xiEst': np.array([]),
            'workGrid': np.array([])
        }

def render():
    """渲染函数型主成分分析页面"""
    st.header("函数型主成分分析(FPCA)")
    st.write("""
    函数型主成分分析(Functional Principal Component Analysis, FPCA)是一种专门用于分析时间序列数据的降维技术。
    它可以将连续时间上的多维数据转换为一系列主成分函数，从而捕捉数据中的主要变化模式。
    
    使用要求：
    1. 数据必须包含患者ID、时间和至少一个特征变量
    2. 建议先对数据进行预处理（如标准化）以获得更好的分析效果
    
    分析结果：
    - 主成分函数：展示数据中最重要的变化模式
    - 得分：每个患者在主成分函数上的投影值
    - 解释方差比：每个主成分解释的数据变异程度
    """)
    
    # 创建子标签页
    pdc_tab1, pdc_tab2, pdc_tab3, pdc_tab4 = st.tabs([
        "📂 数据准备",
        "🔍 数据预处理",
        "📊 主成分提取",
        "📈 结果可视化"
    ])
    
    # 数据准备标签页
    with pdc_tab1:
        st.subheader("数据准备")
        uploaded_file = st.file_uploader("上传数据文件", type=['csv', 'xlsx'], key="pdc_data_upload")
        
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('csv'):
                    df = pd.read_csv(uploaded_file)
                else:
                    df = pd.read_excel(uploaded_file)
                
                st.session_state.pdc_data = df
                st.success("数据上传成功！")
                
                st.subheader("数据预览")
                st.dataframe(df.head())
                
                if st.checkbox("显示数据基本统计信息", key="pdc_show_stats"):
                    st.write(df.describe())
                
            except Exception as e:
                st.error(f"数据上传错误: {str(e)}") 
    
    # 数据预处理标签页
    with pdc_tab2:
        st.subheader("数据预处理")
        
        if 'pdc_data' not in st.session_state:
            st.info("请先在'数据准备'标签页上传数据")
        else:
            df = st.session_state.pdc_data
            
            st.write("请选择数据列:")
            all_columns = df.columns.tolist()
            
            patient_id_col = st.selectbox("选择患者识别列", all_columns)
            time_col = st.selectbox("选择时间识别列", [col for col in all_columns if col != patient_id_col])
            available_feature_cols = [col for col in all_columns if col not in [patient_id_col, time_col]]
            selected_feature_cols = st.multiselect("选择患者特征列", available_feature_cols, default=available_feature_cols)
            
            if selected_feature_cols:
                st.write("缺失值处理方法:")
                missing_method = st.selectbox(
                    "选择缺失值处理方法",
                    ["删除含缺失值的行", "使用均值填充", "使用中位数填充", "使用众数填充"]
                )
                
                st.write("数据标准化:")
                standardize = st.checkbox("对数据进行标准化处理", value=True)
                
                if st.button("应用预处理"):
                    try:
                        processed_data = []
                        for patient_id in df[patient_id_col].unique():
                            patient_data = df[df[patient_id_col] == patient_id].copy()
                            patient_data = patient_data.sort_values(time_col)
                            
                            if missing_method == "删除含缺失值的行":
                                patient_data = patient_data.dropna(subset=selected_feature_cols)
                            else:
                                for col in selected_feature_cols:
                                    if missing_method == "使用均值填充":
                                        patient_data[col] = patient_data[col].fillna(patient_data[col].mean())
                                    elif missing_method == "使用中位数填充":
                                        patient_data[col] = patient_data[col].fillna(patient_data[col].median())
                                    elif missing_method == "使用众数填充":
                                        patient_data[col] = patient_data[col].fillna(patient_data[col].mode().iloc[0])
                            
                            if standardize:
                                scaler = StandardScaler()
                                patient_data[selected_feature_cols] = scaler.fit_transform(patient_data[selected_feature_cols])
                            
                            processed_data.append(patient_data)
                        
                        processed_df = pd.concat(processed_data, axis=0)
                        
                        st.session_state.pdc_processed_data = processed_df
                        st.session_state.pdc_standardize = standardize
                        st.session_state.pdc_patient_id_col = patient_id_col
                        st.session_state.pdc_time_col = time_col
                        st.session_state.pdc_feature_cols = selected_feature_cols
                        
                        st.success("数据预处理完成！")
                        st.write("处理后的数据预览:")
                        st.dataframe(processed_df.head())
                        
                    except Exception as e:
                        st.error(f"预处理错误: {str(e)}")
    
    # 主成分提取标签页
    with pdc_tab3:
        st.subheader("函数型主成分分析")
        
        if 'pdc_processed_data' not in st.session_state:
            st.info("请先完成数据预处理")
        else:
            processed_df = st.session_state.pdc_processed_data
            patient_id_col = st.session_state.pdc_patient_id_col
            time_col = st.session_state.pdc_time_col
            feature_cols = st.session_state.pdc_feature_cols
            
            selected_feature = st.selectbox(
                "选择要分析的特征",
                feature_cols,
                help="每次只能分析一个特征的时间序列数据"
            )
            
            # 分组选项
            group_col = st.selectbox(
                "选择分组列（可选）",
                ["不进行分组"] + [col for col in processed_df.columns if col not in [patient_id_col, time_col, selected_feature]],
                help="选择一个列进行分组分析，每组将单独进行FPCA分析"
            )
            
            # FPCA参数设置
            st.subheader("FPCA参数设置")
            
            st.info("""
            已使用固定参数设置:
            - kernel = "gauss"
            - methodSelectK = "AIC"
            - usergrid = TRUE
            - verbose = TRUE
            
            """)
            
            # 保留这些参数为隐藏值，不再显示给用户
            method_select_k = "AIC自动选择"
            n_components = 3  # 预期会得到3个主成分
            kernel_bandwidth = 1.0  # 默认值，不再使用
            n_grid = 50  # 默认值，不再使用
            
            if st.button("执行FPCA分析"):
                try:
                    # 显示进度条
                    progress_bar = st.progress(0)
                    progress_status = st.empty()
                    progress_status.text("准备数据...")
                    
                    # 首先创建临时数据框
                    temp_df = pd.DataFrame({
                        'ID': [], 
                        'Date': [], 
                        'feature': []
                    })
                    
                    # 记录原始ID顺序，用于匹配
                    original_patient_ids = []
                    
                    # 填充数据
                    for patient_id in processed_df[patient_id_col].unique():
                        patient_data = processed_df[processed_df[patient_id_col] == patient_id].copy()
                        patient_data = patient_data.sort_values(time_col)
                        
                        # 获取该患者的时间和特征数据
                        dates = patient_data[time_col].values
                        values = patient_data[selected_feature].values
                        
                        # 过滤掉NaN值
                        valid_idx = ~np.isnan(values)
                        dates = dates[valid_idx]
                        values = values[valid_idx]
                        
                        if len(dates) > 0:
                            # 添加到临时数据框
                            patient_temp_df = pd.DataFrame({
                                'ID': [patient_id] * len(dates),
                                'Date': dates,
                                'feature': values
                            })
                            temp_df = pd.concat([temp_df, patient_temp_df])
                            
                            # 记录该患者ID
                            if patient_id not in original_patient_ids:
                                original_patient_ids.append(patient_id)
                    
                    # 保存原始ID顺序到session state
                    st.session_state.original_patient_ids = original_patient_ids
                    
                    progress_bar.progress(20)
                    progress_status.text("数据准备完成，开始FPCA分析...")
                    
                    if len(temp_df) == 0:
                        st.error("没有有效的数据可以进行FPCA分析。请检查数据预处理步骤。")
                        return
                    
                    # 使用进阶的错误处理和自定义转换器
                    try:
                        # 确保临时数据框中的所有ID都是字符串
                        temp_df['ID'] = temp_df['ID'].astype(str)
                        
                        # 显示数据类型和格式
                        st.info(f"临时数据框类型: ID={temp_df['ID'].dtype}, Date={temp_df['Date'].dtype}, feature={temp_df['feature'].dtype}")
                        st.info(f"数据大小: {len(temp_df)}行, ID唯一值数量: {temp_df['ID'].nunique()}")
                        
                        # 使用一个大的localconverter上下文
                        with localconverter(get_converter()):    
                            # 将数据框转换为R数据框
                            try:
                                r_df = ro.conversion.py2rpy(temp_df)
                                progress_bar.progress(30)
                                progress_status.text("Python数据转换为R数据完成...")
                                
                                # 定义R代码用于准备FPCA数据
                                r_code = """
                                prepare_fpca_data <- function(df) {
                                  # 按ID分组创建数据列表
                                  Ly <- split(df$feature, df$ID)
                                  Lt <- split(df$Date, df$ID)
                                  return(list(Ly=Ly, Lt=Lt))
                                }
                                """
                                
                                # 在R中使用split函数创建Ly和Lt - 使用安全执行
                                safe_r_exec(r_code)
                                
                                # 调用R函数处理数据
                                try:
                                    r_prepare_data = ro.globalenv['prepare_fpca_data'] 
                                    data_result = r_prepare_data(r_df)
                                    # 将结果保存到R全局环境中
                                    ro.globalenv['data_result'] = data_result
                                    
                                    # 添加诊断代码
                                    diagnostic_code = """
                                    # 检查数据结构并输出信息
                                    cat("数据处理结果诊断:\n")
                                    cat("data_result存在:", exists("data_result"), "\n")
                                    if(exists("data_result")) {
                                      cat("Ly长度:", length(data_result$Ly), "\n")
                                      cat("Lt长度:", length(data_result$Lt), "\n")
                                      cat("第一个患者时间点数:", length(data_result$Ly[[1]]), "\n")
                                    }
                                    """
                                    safe_r_exec(diagnostic_code)
                                    
                                    progress_bar.progress(40)
                                    progress_status.text("R数据预处理完成...")
                                except Exception as e:
                                    st.error(f"调用R函数处理数据时出错: {str(e)}")
                                    st.info("尝试使用备用方法处理数据...")
                                    
                                    # 备用方法直接在R中构建数据
                                    r_backup_code = """
                                    backup_prepare_data <- function(ids, dates, values) {
                                      Ly <- split(values, ids)
                                      Lt <- split(dates, ids)
                                      return(list(Ly=Ly, Lt=Lt))
                                    }
                                    """
                                    safe_r_exec(r_backup_code)
                                    r_backup_data = ro.globalenv['backup_prepare_data']
                                    
                                    # 转换数据为R向量
                                    r_ids = ro.StrVector(temp_df['ID'].tolist())
                                    r_dates = ro.FloatVector(temp_df['Date'].tolist())
                                    r_values = ro.FloatVector(temp_df['feature'].tolist())
                                    
                                    # 使用备用函数
                                    data_result = r_backup_data(r_ids, r_dates, r_values)
                                    # 将结果保存到R全局环境中
                                    ro.globalenv['data_result'] = data_result
                                    progress_bar.progress(40)
                                    progress_status.text("使用备用方法R数据预处理完成...")
                                    
                                    # 添加诊断代码
                                    diagnostic_code = """
                                    # 检查数据结构并输出信息
                                    cat("备用方法数据处理结果诊断:\n")
                                    cat("data_result存在:", exists("data_result"), "\n")
                                    if(exists("data_result")) {
                                      cat("Ly长度:", length(data_result$Ly), "\n")
                                      cat("Lt长度:", length(data_result$Lt), "\n")
                                      cat("第一个患者时间点数:", length(data_result$Ly[[1]]), "\n")
                                    }
                                    """
                                    safe_r_exec(diagnostic_code)
                                
                                # 检查可用的FPCA选项
                                check_options_code = """
                                # 尝试获取FPCA选项的信息
                                tryCatch({
                                  # 查找CheckOptions函数
                                  env <- asNamespace("fdapace")
                                  if(exists("CheckOptions", envir = env)) {
                                    cat("fdapace包中找到CheckOptions函数\n")
                                  } else {
                                    cat("fdapace包中未找到CheckOptions函数，可能使用其他验证方法\n")
                                  }
                                  
                                  # 加载参数文档
                                  if(exists("FPCA", where = asNamespace("fdapace"))) {
                                      cat("检查FPCA函数接受的参数:\n")
                                      # 获取函数形参
                                      formalArgs <- names(formals(fdapace::FPCA))
                                      cat("FPCA形参:", paste(formalArgs, collapse=", "), "\n")
                                      
                                      # 尝试调用helpText获取更多信息
                                      cat("尝试获取帮助文档...\n")
                                      tryCatch({
                                        args <- formals(fdapace::FPCA)
                                        if("optns" %in% names(args)) {
                                          cat("optns是FPCA的参数\n")
                                        }
                                      }, error = function(e) {
                                        cat("获取帮助信息出错:", e$message, "\n")
                                      })
                                  }
                                }, error = function(e) {
                                  cat("获取选项信息时出错:", e$message, "\n")
                                })
                                """
                                safe_r_exec(check_options_code)
                                
                                # 构建FPCA分析的R代码
                                fpca_code = f"""
                                # 检查data_result是否存在
                                if(exists('data_result')) {{
                                    # 获取Ly和Lt变量
                                    Ly <- data_result$Ly
                                    Lt <- data_result$Lt
                                    
                                    # 保存原始ID顺序和数据，用于后续确保正确的ID-得分对应关系
                                    fpca_original_ids <- names(Ly)
                                    cat("FPCA分析前的原始ID顺序:", paste(fpca_original_ids, collapse=", "), "\n")
                                    
                                    # 执行FPCA分析
                                    fpca_result <- FPCA(
                                      Ly = Ly,
                                      Lt = Lt,
                                      optns = list(
                                        kernel = 'gauss',
                                        methodSelectK = 'AIC',
                                        usergrid = TRUE,
                                        verbose = TRUE
                                      )
                                    )
                                    
                                    # 确保ID顺序与得分顺序匹配
                                    if(exists("fpca_result") && !is.null(fpca_result$xiEst)) {{
                                        # 提取得分矩阵
                                        xiEst_matrix <- fpca_result$xiEst
                                        
                                        # 如果结果中包含输入数据，确保ID顺序正确
                                        if(!is.null(fpca_result$inputData) && !is.null(fpca_result$inputData$Ly)) {{
                                            result_ids <- names(fpca_result$inputData$Ly)
                                            if(length(result_ids) > 0) {{
                                                fpca_result_ids <- result_ids
                                                cat("FPCA结果中的ID顺序:", paste(fpca_result_ids, collapse=", "), "\n")
                                            }} else {{
                                                fpca_result_ids <- fpca_original_ids
                                                cat("使用原始ID顺序，因为结果中没有ID\n")
                                            }}
                                        }} else {{
                                            fpca_result_ids <- fpca_original_ids
                                            cat("使用原始ID顺序，因为结果中没有输入数据\n")
                                        }}
                                        
                                        # 保存ID-得分映射表（数据框格式，便于精确提取）
                                        scores_df <- as.data.frame(xiEst_matrix)
                                        
                                        # 确保列名正确
                                        if(ncol(scores_df) == 1) {{
                                            colnames(scores_df) <- c("PC1")
                                        }} else if(ncol(scores_df) == 2) {{
                                            colnames(scores_df) <- c("PC1", "PC2")
                                        }} else if(ncol(scores_df) == 3) {{
                                            colnames(scores_df) <- c("PC1", "PC2", "PC3")
                                        }} else {{
                                            colnames(scores_df) <- paste0("PC", 1:ncol(scores_df))
                                        }}
                                        
                                        # 添加ID列
                                        if(length(fpca_result_ids) == nrow(scores_df)) {{
                                            scores_df$ID <- fpca_result_ids
                                            cat("成功添加ID列到得分表\n")
                                        }} else {{
                                            cat("警告: ID数量(", length(fpca_result_ids), ")与得分行数(", nrow(scores_df), ")不匹配\n")
                                            # 用行号作为ID备用
                                            scores_df$ID <- paste0("row_", 1:nrow(scores_df))
                                        }}
                                        
                                        # 打印得分表预览
                                        cat("得分表预览（前5行）:\n")
                                        if(nrow(scores_df) > 0) {{
                                            preview_rows <- min(5, nrow(scores_df))
                                            print(scores_df[1:preview_rows, ])
                                        }}
                                        
                                        # 保存得分数据框到全局环境
                                        fpca_scores_with_ids <- scores_df
                                        
                                        cat("已创建带ID的得分映射表，包含", nrow(scores_df), "行和", ncol(scores_df), "列\n")
                                        
                                        # 为确保数据正确，创建单独的ID-得分对应向量
                                        n_pcs <- ncol(xiEst_matrix)
                                        for(i in 1:n_pcs) {{
                                            assign(paste0("pc", i, "_scores"), xiEst_matrix[, i])
                                        }}
                                        # 保存ID向量
                                        fpca_id_vector <- fpca_result_ids
                                    }}
                                }} else {{
                                    stop("数据对象'data_result'未找到，请检查数据处理步骤")
                                }}
                                """
                                
                                # 安全执行FPCA分析
                                safe_r_exec(fpca_code)
                                
                                # 检查FPCA结果是否成功创建
                                check_result_code = """
                                cat("FPCA结果检查:\n")
                                cat("fpca_result存在:", exists("fpca_result"), "\n")
                                if(exists("fpca_result")) {
                                  cat("fpca_result包含的元素:", paste(names(fpca_result), collapse=", "), "\n")
                                  cat("提取的主成分数量:", length(fpca_result$lambda), "\n")
                                }
                                """
                                safe_r_exec(check_result_code)
                                
                                progress_bar.progress(70)
                                progress_status.text("FPCA分析完成，提取结果...")
                                
                                # 获取带ID的得分映射表
                                try:
                                    # 检查是否存在带ID的得分映射表
                                    id_scores_mapping_code = """
                                    if(exists("fpca_scores_with_ids")) {
                                        cat("找到带ID的得分映射表\n")
                                        cat("维度:", nrow(fpca_scores_with_ids), "行 x", ncol(fpca_scores_with_ids), "列\n")
                                        cat("列名:", paste(colnames(fpca_scores_with_ids), collapse=", "), "\n")
                                        
                                        # 提取ID列到单独的向量
                                        fpca_mapped_ids <- as.character(fpca_scores_with_ids$ID)
                                        cat("映射表中的ID:", length(fpca_mapped_ids), "个\n")
                                        cat("前5个ID:", paste(head(fpca_mapped_ids, 5), collapse=", "), "\n")
                                        
                                        # 如果fpca_original_ids存在，比较顺序
                                        if(exists("fpca_original_ids")) {
                                            identical_order <- identical(fpca_mapped_ids, fpca_original_ids)
                                            cat("ID顺序与原始顺序一致:", identical_order, "\n")
                                            
                                            if(!identical_order) {
                                                # 找出不同的位置
                                                for(i in 1:min(length(fpca_mapped_ids), length(fpca_original_ids))) {
                                                    if(fpca_mapped_ids[i] != fpca_original_ids[i]) {
                                                        cat("第一处不同: 位置", i, "- 映射表ID:", fpca_mapped_ids[i], 
                                                            "原始ID:", fpca_original_ids[i], "\n")
                                                        break
                                                    }
                                                }
                                            }
                                        }
                                        
                                        # 导出得分矩阵的行名和列名，用于调试
                                        cat("得分矩阵信息:\n")
                                        for(i in 1:min(5, nrow(fpca_scores_with_ids))) {
                                            row_data <- paste(as.character(fpca_scores_with_ids[i, ]), collapse=", ")
                                            cat("行", i, ":", row_data, "\n")
                                        }
                                    } else {
                                        cat("未找到带ID的得分映射表\n")
                                    }
                                    
                                    # 检查是否存在单独的ID向量和得分向量
                                    if(exists("fpca_id_vector")) {
                                        cat("找到ID向量，长度:", length(fpca_id_vector), "\n")
                                        cat("前5个ID:", paste(head(fpca_id_vector, 5), collapse=", "), "\n")
                                        
                                        # 检查各主成分得分向量
                                        for(i in 1:3) {
                                            pc_name <- paste0("pc", i, "_scores")
                                            if(exists(pc_name)) {
                                                pc_scores <- get(pc_name)
                                                cat(pc_name, "存在，长度:", length(pc_scores), "\n")
                                                cat("前5个得分:", paste(head(pc_scores, 5), collapse=", "), "\n")
                                            }
                                        }
                                    }
                                    """
                                    safe_r_exec(id_scores_mapping_code)
                                    
                                    # 尝试直接从R环境提取ID和得分向量
                                    id_vector = None
                                    pc_scores = []
                                    
                                    if 'fpca_id_vector' in ro.globalenv.keys():
                                        id_vector = list(ro.globalenv['fpca_id_vector'])
                                        st.info(f"直接从R环境提取到ID向量，包含{len(id_vector)}个ID")
                                        
                                        # 提取各主成分得分向量
                                        for i in range(1, 4):  # 尝试提取3个主成分
                                            pc_name = f"pc{i}_scores"
                                            if pc_name in ro.globalenv.keys():
                                                pc_score = np.array(ro.globalenv[pc_name])
                                                pc_scores.append(pc_score)
                                                st.info(f"提取到{pc_name}，长度: {len(pc_score)}")
                                        
                                        # 如果成功提取了ID和至少一个得分向量，创建新的映射表
                                        if id_vector and pc_scores:
                                            scores_array = np.column_stack(pc_scores)
                                            
                                            # 创建新的得分映射表
                                            scores_df = pd.DataFrame(scores_array, 
                                                                     columns=[f"PC{i+1}" for i in range(len(pc_scores))])
                                            scores_df['ID'] = id_vector
                                            
                                            # 保存到session state
                                            st.session_state.scores_with_ids_df = scores_df
                                            st.success(f"成功创建得分映射表: {scores_df.shape[0]}行 x {scores_df.shape[1]}列")
                                            
                                            # 显示前几行
                                            st.write("得分映射表预览:")
                                            st.write(scores_df.head())
                                            
                                            # 对比session_state中保存的原始患者ID
                                            if 'original_patient_ids' in st.session_state:
                                                original_ids = st.session_state.original_patient_ids
                                                st.info(f"原始患者ID数量: {len(original_ids)}")
                                                
                                                # 检查ID是否匹配
                                                matched_ids = set(str(id) for id in id_vector).intersection(
                                                    set(str(id) for id in original_ids))
                                                st.info(f"ID匹配情况: {len(matched_ids)}/{len(original_ids)}")
                                                
                                                # 如果匹配不完全，显示前几个不匹配的ID
                                                if len(matched_ids) < len(original_ids):
                                                    unmatched = [id for id in original_ids if str(id) not in 
                                                                set(str(id) for id in id_vector)]
                                                    st.warning(f"未匹配的原始ID示例: {unmatched[:5]}")
                                        
                                        # 如果上面的方法失败，尝试获取带ID的得分映射表
                                        if 'fpca_scores_with_ids' in ro.globalenv.keys() and 'scores_with_ids_df' not in st.session_state:
                                            r_scores_df = ro.globalenv['fpca_scores_with_ids']
                                            # 将R数据框转换为pandas数据框
                                            try:
                                                scores_with_ids_df = pd.DataFrame(r_scores_df)
                                                st.info(f"从R数据框提取得分映射表，包含{len(scores_with_ids_df)}行数据")
                                                
                                                # 保存映射表到session_state，供后续使用
                                                st.session_state.scores_with_ids_df = scores_with_ids_df
                                                
                                                # 显示前几行
                                                st.write("从R数据框提取的得分映射表:")
                                                st.write(scores_with_ids_df.head())
                                            except Exception as e:
                                                st.warning(f"转换得分映射表时出错: {str(e)}")
                                except Exception as e:
                                    st.warning(f"获取得分映射表时出错: {str(e)}")
                                
                                # 获取FPCA结果
                                try:
                                    st.info("正在从R环境提取FPCA结果...")
                                    
                                    # 尝试手动提取R结果
                                    manual_extract_code = """
                                    if(exists("fpca_result")) {
                                        # 创建一个数据框来保存结果
                                        if("lambda" %in% names(fpca_result)) {
                                            # 提取各主要组件
                                            lambda_values <- as.numeric(fpca_result$lambda)
                                            # 确保提取成功
                                            cat("Lambda提取:", length(lambda_values), "个值\n")
                                            
                                            # 保存到全局环境
                                            fpca_lambda <- lambda_values
                                            fpca_mu <- as.numeric(fpca_result$mu)
                                            fpca_workgrid <- as.numeric(fpca_result$workGrid)
                                            
                                            # 提取phi和xiEst
                                            # 这些通常是矩阵
                                            if(is.matrix(fpca_result$phi)) {
                                                fpca_phi <- fpca_result$phi
                                                cat("Phi维度:", nrow(fpca_phi), "x", ncol(fpca_phi), "\n")
                                            } else {
                                                # 可能是向量，转为矩阵
                                                fpca_phi <- as.matrix(fpca_result$phi)
                                                cat("Phi为向量，转为矩阵:", length(fpca_phi), "\n")
                                            }
                                            
                                            if(is.matrix(fpca_result$xiEst)) {
                                                fpca_xiEst <- fpca_result$xiEst
                                                cat("xiEst维度:", nrow(fpca_xiEst), "x", ncol(fpca_xiEst), "\n")
                                            } else {
                                                # 可能是向量，转为矩阵
                                                fpca_xiEst <- as.matrix(fpca_result$xiEst)
                                                cat("xiEst为向量，转为矩阵:", length(fpca_xiEst), "\n")
                                            }
                                            
                                            cat("提取并保存了所有FPCA结果组件\n")
                                        } else {
                                            cat("错误: fpca_result中没有找到lambda\n")
                                        }
                                    } else {
                                        cat("错误: fpca_result不存在\n")
                                    }
                                    """
                                    safe_r_exec(manual_extract_code)
                                    
                                    # 现在尝试从全局环境获取各个组件
                                    lambda_values = np.array(ro.globalenv['fpca_lambda']) if 'fpca_lambda' in ro.globalenv.keys() else np.array([])
                                    mu = np.array(ro.globalenv['fpca_mu']) if 'fpca_mu' in ro.globalenv.keys() else np.array([])
                                    grid_points = np.array(ro.globalenv['fpca_workgrid']) if 'fpca_workgrid' in ro.globalenv.keys() else np.array([])
                                    
                                    # 尝试获取矩阵数据
                                    try:
                                        if 'fpca_phi' in ro.globalenv.keys():
                                            phi = np.array(ro.globalenv['fpca_phi'])
                                            st.info(f"提取phi成功，维度: {phi.shape}")
                                        else:
                                            phi = np.array([])
                                            st.warning("未找到phi数据")
                                            
                                        if 'fpca_xiEst' in ro.globalenv.keys():
                                            scores = np.array(ro.globalenv['fpca_xiEst'])
                                            st.info(f"提取scores成功，维度: {scores.shape}")
                                        else:
                                            scores = np.array([])
                                            st.warning("未找到scores数据")
                                    except Exception as e:
                                        st.error(f"提取矩阵数据时出错: {str(e)}")
                                        phi = np.array([])
                                        scores = np.array([])
                                    
                                    # 合并结果
                                    result_data = {
                                        'lambda': lambda_values,
                                        'phi': phi,
                                        'mu': mu,
                                        'xiEst': scores,
                                        'workGrid': grid_points
                                    }
                                    
                                    # 检查数据
                                    for key, value in result_data.items():
                                        st.info(f"{key}: 形状 {value.shape if hasattr(value, 'shape') else '标量'}, 数据类型 {value.dtype}")
                                        if value.size == 0:
                                            st.warning(f"{key}是空数组!")
                                except Exception as e:
                                    st.error(f"获取R环境中的FPCA结果出错: {str(e)}")
                                    traceback.print_exc()
                                    return
                                
                                # 检查结果数据
                                if all(v.size == 0 for v in result_data.values()):
                                    st.error("无法提取FPCA分析结果，请检查数据格式")
                                    return
                                
                                # 处理结果，将R结果转换为Python格式
                                try:
                                    lambda_values = result_data['lambda'] if 'lambda' in result_data and result_data['lambda'].size > 0 else np.array([])
                                    phi = result_data['phi'] if 'phi' in result_data and result_data['phi'].size > 0 else np.array([])
                                    mu = result_data['mu'] if 'mu' in result_data and result_data['mu'].size > 0 else np.array([])
                                    scores = result_data['xiEst'] if 'xiEst' in result_data and result_data['xiEst'].size > 0 else np.array([])
                                    grid_points = result_data['workGrid'] if 'workGrid' in result_data and result_data['workGrid'].size > 0 else np.array([])
                                    
                                    # 确保所有提取的数组有正确的维度
                                    if phi.size > 0 and phi.ndim == 1:
                                        phi = phi.reshape(-1, 1)
                                        st.info(f"已将phi重新整形为: {phi.shape}")
                                    
                                    if scores.size > 0 and scores.ndim == 1:
                                        scores = scores.reshape(-1, 1)
                                        st.info(f"已将scores重新整形为: {scores.shape}")
                                    
                                    progress_bar.progress(80)
                                    progress_status.text("构建可视化数据...")
                                    
                                    # 计算解释方差比
                                    try:
                                        if lambda_values.size > 0:
                                            lambda_sum = np.sum(lambda_values)
                                            if lambda_sum > 0:
                                                explained_variance = lambda_values / lambda_sum
                                                st.info(f"计算了{len(explained_variance)}个解释方差比")
                                            else:
                                                explained_variance = np.array([1.0])  # 只有一个成分时
                                                st.warning("特征值和为0，使用默认解释方差比[1.0]")
                                        else:
                                            explained_variance = np.array([])
                                            st.warning("没有计算解释方差比，因为lambda为空")
                                    except Exception as e:
                                        st.error(f"计算解释方差比时出错: {str(e)}")
                                        explained_variance = np.array([1.0]) if lambda_values.size > 0 else np.array([])
                                    
                                    # 保存结果
                                    fpca_results_dict = {
                                        'components': phi,
                                        'mean_function': mu,
                                        'scores': scores,
                                        'explained_variance': lambda_values,
                                        'explained_variance_ratio': explained_variance,
                                        'grid_points': grid_points,
                                        'feature': selected_feature
                                    }
                                    
                                    # 如果存在带ID的得分映射表，也保存
                                    if 'scores_with_ids_df' in st.session_state:
                                        fpca_results_dict['scores_with_ids_df'] = st.session_state.scores_with_ids_df
                                    
                                    # 如果存在原始ID顺序，也保存
                                    if 'original_patient_ids' in st.session_state:
                                        fpca_results_dict['original_patient_ids'] = st.session_state.original_patient_ids
                                    
                                    # 保存完整结果
                                    st.session_state.fpca_results = fpca_results_dict
                                    
                                    progress_bar.progress(100)
                                    progress_status.text("FPCA分析完成！")
                                    
                                    # 显示结果摘要
                                    st.success("FPCA分析成功！")
                                    
                                    # 显示主成分数量和解释方差比
                                    n_pcs = phi.shape[1] if phi.ndim > 1 else 1
                                    st.write(f"提取了{n_pcs}个主成分函数")
                                    
                                    if explained_variance.size > 0:
                                        st.write("各主成分解释方差比:")
                                        for i, ratio in enumerate(explained_variance):
                                            st.write(f"PC{i+1}: {ratio:.4f} ({ratio*100:.2f}%)")
                                        
                                        # 显示累计解释方差
                                        cumulative_var = np.cumsum(explained_variance)
                                        st.write(f"前{n_pcs}个主成分累计解释方差比: {cumulative_var[-1]:.4f} ({cumulative_var[-1]*100:.2f}%)")
                                    
                                    # 添加下载功能
                                    st.subheader("下载主成分数据")
                                    
                                    # 在session_state中保存下载选项，避免每次点击都重置
                                    if 'fpca_download_option' not in st.session_state:
                                        st.session_state.fpca_download_option = "主成分函数数据"
                                        
                                    # 创建下载按钮选项
                                    st.session_state.fpca_download_option = st.radio(
                                        "选择要下载的数据:",
                                        ["主成分函数数据", "患者得分数据", "完整FPCA结果"],
                                        key="fpca_download_radio"
                                    )
                                    
                                    # 根据选择提供下载按钮
                                    if st.session_state.fpca_download_option == "主成分函数数据":
                                        # 创建主成分函数数据框
                                        pc_cols = [f"PC{i+1}" for i in range(phi.shape[1])]
                                        pc_df = pd.DataFrame(phi, columns=pc_cols)
                                        pc_df["grid_points"] = grid_points
                                        pc_df["mean_function"] = mu
                                        
                                        # 转换为CSV并提供下载
                                        csv = pc_df.to_csv(index=False)
                                        st.download_button(
                                            label="下载主成分函数数据",
                                            data=csv,
                                            file_name=f"fpca_components_{selected_feature}.csv",
                                            mime="text/csv",
                                            key="download_components"
                                        )
                                        
                                    elif st.session_state.fpca_download_option == "患者得分数据":
                                        # 创建患者得分数据框
                                        score_cols = [f"PC{i+1}_score" for i in range(scores.shape[1])]
                                        
                                        # 获取实际参与FPCA分析的患者ID
                                        fpca_patient_ids = []
                                        with localconverter(get_converter()):
                                            try:
                                                # 尝试从保存的FPCA结果获取患者ID
                                                if 'fpca_result' in ro.globalenv.keys():
                                                    # 从R环境中获取参与FPCA分析的患者ID
                                                    get_ids_code = """
                                                    if(exists('fpca_result') && !is.null(fpca_result$inputData)) {
                                                        fpca_patient_names <- names(fpca_result$inputData$Ly)
                                                        cat("参与FPCA分析的患者数量:", length(fpca_patient_names), "\n")
                                                        # 保存到全局变量
                                                        fpca_ids <- fpca_patient_names
                                                    } else {
                                                        cat("无法从fpca_result获取患者ID\n")
                                                        fpca_ids <- names(data_result$Ly)
                                                    }
                                                    """
                                                    safe_r_exec(get_ids_code)
                                                    
                                                    if 'fpca_ids' in ro.globalenv.keys():
                                                        fpca_patient_ids = list(ro.globalenv['fpca_ids'])
                                                        st.info(f"从R获取到{len(fpca_patient_ids)}个有效患者ID")
                                            except Exception as e:
                                                st.warning(f"获取R环境中患者ID时出错: {str(e)}")
                                        
                                        # 如果无法从R获取ID，则使用已存储在session_state中的患者ID或原始数据框
                                        if not fpca_patient_ids and 'pdc_processed_data' in st.session_state:
                                            # 使用预处理数据中的患者ID
                                            processed_df = st.session_state.pdc_processed_data
                                            patient_id_col = st.session_state.pdc_patient_id_col
                                            fpca_patient_ids = processed_df[patient_id_col].unique().tolist()
                                            st.info(f"使用预处理数据中的{len(fpca_patient_ids)}个患者ID")
                                            
                                        # 创建所有原始患者ID的数据框
                                        all_patient_ids = processed_df[patient_id_col].unique()
                                        score_df = pd.DataFrame({"patient_id": all_patient_ids})
                                        
                                        # 为每个主成分创建得分列，初始值为NaN
                                        for col in score_cols:
                                            score_df[col] = np.nan
                                            
                                        # 填充有得分的患者数据 - 避免修改session状态
                                        # 确保代码不会修改session_state中的数据
                                        # 优先使用映射表进行精确匹配
                                        if 'scores_with_ids_df' in st.session_state:
                                            # 使用保存的映射表
                                            scores_df = st.session_state.scores_with_ids_df
                                            
                                            # 创建ID到得分的精确映射字典
                                            scores_dict = {}
                                            id_col = 'ID' if 'ID' in scores_df.columns else scores_df.columns[-1]
                                            
                                            # 显示调试信息
                                            st.info(f"得分映射表中的ID列: {id_col}，包含数据类型: {scores_df[id_col].dtype}")
                                            st.info(f"得分映射表中的前5个ID: {scores_df[id_col].iloc[:5].tolist()}")
                                            st.info(f"得分数据框形状: {scores_df.shape}")
                                            
                                            # 确保所有ID都被转换为字符串进行比较
                                            for _, row in scores_df.iterrows():
                                                patient_id = str(row[id_col])
                                                # 获取该行中的得分列（除ID列外的所有列）
                                                pc_scores = [row[col] for col in scores_df.columns if col != id_col]
                                                scores_dict[patient_id] = pc_scores
                                            
                                            # 显示all_patient_ids的信息
                                            st.info(f"原始患者ID数量: {len(all_patient_ids)}")
                                            st.info(f"前5个原始患者ID: {all_patient_ids[:5]}")
                                            
                                            # 显示scores_dict的信息
                                            st.info(f"ID-得分映射字典包含 {len(scores_dict)} 个ID")
                                            sample_ids = list(scores_dict.keys())[:5]
                                            st.info(f"映射字典中的前5个ID: {sample_ids}")
                                            
                                            # 创建ID转换后的集合，用于调试
                                            str_all_patient_ids = set(str(id) for id in all_patient_ids)
                                            str_dict_keys = set(scores_dict.keys())
                                            
                                            # 计算交集大小
                                            intersection = str_all_patient_ids.intersection(str_dict_keys)
                                            st.info(f"ID匹配率: {len(intersection)}/{len(all_patient_ids)} 个患者ID可以在映射表中找到")
                                            
                                            # 如果匹配率低，提供不匹配ID的例子
                                            if len(intersection) < len(all_patient_ids) * 0.9:  # 如果匹配率低于90%
                                                unmatched = [id for id in all_patient_ids if str(id) not in str_dict_keys]
                                                st.warning(f"未匹配的ID示例: {unmatched[:5]}")
                                            
                                            st.info(f"使用精确ID映射表，包含{len(scores_dict)}个患者")
                                        else:
                                            # 使用之前的方法作为备选
                                            scores_dict = {}
                                            for i, patient_id in enumerate(fpca_patient_ids):
                                                if i < len(scores):
                                                    # 将当前患者的所有主成分得分添加到字典中
                                                    scores_dict[str(patient_id)] = scores[i]
                                            
                                            st.info(f"使用索引位置匹配，包含{len(scores_dict)}个患者")
                                        
                                        # 然后根据字典填充得分数据框
                                        for i, patient_id in enumerate(all_patient_ids):
                                            # 尝试获取患者得分 - 使用字符串形式匹配
                                            if str(patient_id) in scores_dict:
                                                patient_scores = scores_dict[str(patient_id)]
                                                # 填充该患者的得分
                                                for j, col in enumerate(score_cols):
                                                    if j < len(patient_scores):
                                                        score_df.loc[i, col] = patient_scores[j]
                                            else:
                                                # 尝试其他可能的ID格式
                                                alt_id = f"row_{i+1}"  # 尝试行号格式的ID
                                                if alt_id in scores_dict:
                                                    patient_scores = scores_dict[alt_id]
                                                    for j, col in enumerate(score_cols):
                                                        if j < len(patient_scores):
                                                            score_df.loc[i, col] = patient_scores[j]
                                                            
                                        # 显示匹配统计信息
                                        valid_scores = score_df[score_cols[0]].notna().sum()
                                        matched_ids = [id for id in all_patient_ids if str(id) in scores_dict]
                                        st.info(f"总共{len(all_patient_ids)}个患者，找到{len(scores_dict)}个得分集，成功匹配{valid_scores}个患者得分")
                                        
                                        # 显示得分表前几行，帮助诊断
                                        st.write("患者得分表预览：")
                                        st.write(score_df.head(10))
                                except Exception as e:
                                    st.error(f"处理FPCA结果时出错: {str(e)}")
                                    traceback.print_exc()
                                    return
                            
                            except Exception as e:
                                st.error(f"转换数据到R时出错: {str(e)}")
                                traceback.print_exc()
                                return
                    except Exception as e:
                        st.error(f"FPCA数据准备时出错: {str(e)}")
                        traceback.print_exc()
                        return
                    
                except Exception as e:
                    st.error(f"FPCA分析错误: {str(e)}")
                    traceback.print_exc()
    
    # 结果可视化标签页
    with pdc_tab4:
        st.subheader("结果可视化")
        
        if 'fpca_results' not in st.session_state:
            st.info("请先执行FPCA分析")
        else:
            fpca_results = st.session_state.fpca_results
            
            viz_type = st.selectbox(
                "选择可视化类型",
                ["主成分函数", "患者得分分布", "方差解释率"]
            )
            
            if viz_type == "主成分函数":
                fig, ax = plt.subplots(figsize=(10, 6))
                for i in range(fpca_results['components'].shape[1]):
                    ax.plot(fpca_results['grid_points'], 
                           fpca_results['components'][:, i],
                           label=f'PC{i+1}')
                ax.set_title("主成分函数")
                ax.set_xlabel("时间")
                ax.set_ylabel("值")
                ax.legend()
                st.pyplot(fig)
                plt.close()
                
            elif viz_type == "患者得分分布":
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.scatter(fpca_results['scores'][:, 0], 
                          fpca_results['scores'][:, 1],
                          alpha=0.6)
                ax.set_title("患者得分分布")
                ax.set_xlabel("PC1")
                ax.set_ylabel("PC2")
                st.pyplot(fig)
                plt.close()
                
            elif viz_type == "方差解释率":
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.bar(range(len(fpca_results['explained_variance_ratio'])), 
                      fpca_results['explained_variance_ratio'], 
                      alpha=0.6,
                      label='各主成分')
                ax.plot(np.cumsum(fpca_results['explained_variance_ratio']), 
                       'r-o',
                       label='累计解释率')
                ax.set_title("方差解释率")
                ax.set_xlabel("主成分数量")
                ax.set_ylabel("解释方差比")
                ax.legend()
                st.pyplot(fig)
                plt.close()

            # 添加在结果可视化页面的下载部分
            st.subheader("下载分析结果")
            
            # 获取已保存的结果
            results = fpca_results
            phi = results['components']
            mu = results['mean_function']
            scores = results['scores']
            grid_points = results['grid_points']
            lambda_values = results['explained_variance']
            explained_variance = results['explained_variance_ratio']
            selected_feature = results['feature']
            
            # 计算累计解释方差
            cumulative_var = np.cumsum(explained_variance)
            
            # 下载选项
            download_option = st.radio(
                "选择要下载的数据:",
                ["主成分函数数据", "患者得分数据", "完整FPCA结果"],
                key="viz_download_option"
            )
            
            if download_option == "主成分函数数据":
                # 创建主成分函数数据框
                pc_cols = [f"PC{i+1}" for i in range(phi.shape[1])]
                pc_df = pd.DataFrame(phi, columns=pc_cols)
                pc_df["grid_points"] = grid_points
                pc_df["mean_function"] = mu
                
                # 转换为CSV并提供下载
                csv = pc_df.to_csv(index=False)
                st.download_button(
                    label="下载主成分函数数据",
                    data=csv,
                    file_name=f"fpca_components_{selected_feature}.csv",
                    mime="text/csv",
                    key="viz_download_components"
                )
            
            elif download_option == "患者得分数据":
                # 处理得分数据
                score_cols = [f"PC{i+1}_score" for i in range(scores.shape[1])]
                
                # 获取原始患者ID，不修改session状态
                if 'pdc_processed_data' in st.session_state:
                    processed_df = st.session_state.pdc_processed_data
                    patient_id_col = st.session_state.pdc_patient_id_col
                    
                    # 创建所有原始患者ID的数据框，使用当前存在的变量
                    all_patient_ids = processed_df[patient_id_col].unique()
                    score_df = pd.DataFrame({"patient_id": all_patient_ids})
                    
                    # 为每个主成分创建得分列，初始值为NaN
                    for col in score_cols:
                        score_df[col] = np.nan
                    
                    # 填充有效的得分数据，避免修改session状态
                    # 从fpca_results中获取scores和实际参与FPCA分析的患者ID
                    scores = fpca_results['scores']
                    
                    # 尝试从session_state中找到用于FPCA分析的患者ID
                    # 假设R分析中保留了原始顺序
                    original_ids = processed_df[patient_id_col].unique().tolist()
                    
                    # 创建ID到得分的映射
                    scores_dict = {}
                    for i, patient_id in enumerate(original_ids):
                        if i < len(scores):
                            scores_dict[str(patient_id)] = scores[i]
                    
                    # 使用映射填充数据
                    for i, patient_id in enumerate(all_patient_ids):
                        if str(patient_id) in scores_dict:
                            patient_scores = scores_dict[str(patient_id)]
                            for j, col in enumerate(score_cols):
                                if j < len(patient_scores):
                                    score_df.loc[i, col] = patient_scores[j]
                else:
                    # 如果没有患者ID信息，创建简单数据框
                    score_df = pd.DataFrame()
                    for i, col in enumerate(score_cols):
                        score_df[col] = scores[:, i]
                    score_df['patient_id'] = [f"Patient_{i+1}" for i in range(len(scores))]
                
                # 使用唯一的key防止状态冲突
                csv = score_df.to_csv(index=False)
                st.download_button(
                    label="下载患者得分数据",
                    data=csv,
                    file_name=f"fpca_scores_{selected_feature}.csv",
                    mime="text/csv",
                    key="viz_download_scores_unique"
                )
            
            else:  # 完整FPCA结果
                # 创建结果汇总数据
                # 1. 主成分函数和时间点
                pc_cols = [f"PC{i+1}" for i in range(phi.shape[1])]
                pc_df = pd.DataFrame(phi, columns=pc_cols)
                pc_df["grid_points"] = grid_points
                pc_df["mean_function"] = mu
                
                # 2. 患者得分
                score_cols = [f"PC{i+1}_score" for i in range(scores.shape[1])]
                
                # 获取原始患者ID
                if 'pdc_processed_data' in st.session_state:
                    processed_df = st.session_state.pdc_processed_data
                    patient_id_col = st.session_state.pdc_patient_id_col
                    
                    # 创建所有原始患者ID的数据框
                    all_patient_ids = processed_df[patient_id_col].unique()
                    score_df = pd.DataFrame({"patient_id": all_patient_ids})
                    
                    # 为每个主成分创建得分列，初始值为NaN
                    for col in score_cols:
                        score_df[col] = np.nan
                    
                    # 填充有得分的患者数据
                    # 优先使用映射表进行精确匹配
                    if 'scores_with_ids_df' in st.session_state:
                        # 使用保存的映射表
                        scores_df = st.session_state.scores_with_ids_df
                        
                        # 创建ID到得分的精确映射字典
                        scores_dict = {}
                        id_col = 'ID' if 'ID' in scores_df.columns else scores_df.columns[-1]
                        
                        # 显示调试信息
                        st.info(f"得分映射表中的ID列: {id_col}，包含数据类型: {scores_df[id_col].dtype}")
                        st.info(f"得分映射表中的前5个ID: {scores_df[id_col].iloc[:5].tolist()}")
                        st.info(f"得分数据框形状: {scores_df.shape}")
                        
                        # 确保所有ID都被转换为字符串进行比较
                        for _, row in scores_df.iterrows():
                            patient_id = str(row[id_col])
                            # 获取该行中的得分列（除ID列外的所有列）
                            pc_scores = [row[col] for col in scores_df.columns if col != id_col]
                            scores_dict[patient_id] = pc_scores
                        
                        # 显示all_patient_ids的信息
                        st.info(f"原始患者ID数量: {len(all_patient_ids)}")
                        st.info(f"前5个原始患者ID: {all_patient_ids[:5]}")
                        
                        # 显示scores_dict的信息
                        st.info(f"ID-得分映射字典包含 {len(scores_dict)} 个ID")
                        sample_ids = list(scores_dict.keys())[:5]
                        st.info(f"映射字典中的前5个ID: {sample_ids}")
                        
                        # 创建ID转换后的集合，用于调试
                        str_all_patient_ids = set(str(id) for id in all_patient_ids)
                        str_dict_keys = set(scores_dict.keys())
                        
                        # 计算交集大小
                        intersection = str_all_patient_ids.intersection(str_dict_keys)
                        st.info(f"ID匹配率: {len(intersection)}/{len(all_patient_ids)} 个患者ID可以在映射表中找到")
                        
                        # 如果匹配率低，提供不匹配ID的例子
                        if len(intersection) < len(all_patient_ids) * 0.9:  # 如果匹配率低于90%
                            unmatched = [id for id in all_patient_ids if str(id) not in str_dict_keys]
                            st.warning(f"未匹配的ID示例: {unmatched[:5]}")
                        
                        st.info(f"使用精确ID映射表，包含{len(scores_dict)}个患者")
                    else:
                        # 使用传统方法作为备选
                        scores = fpca_results['scores']
                        
                        # 尝试从session_state中找到用于FPCA分析的患者ID
                        # 假设R分析中保留了原始顺序
                        original_ids = processed_df[patient_id_col].unique().tolist()
                        
                        # 创建ID到得分的映射
                        scores_dict = {}
                        for i, patient_id in enumerate(original_ids):
                            if i < len(scores):
                                scores_dict[str(patient_id)] = scores[i]
                        
                        # 使用映射填充数据
                        for i, patient_id in enumerate(all_patient_ids):
                            if str(patient_id) in scores_dict:
                                patient_scores = scores_dict[str(patient_id)]
                                for j, col in enumerate(score_cols):
                                    if j < len(patient_scores):
                                        score_df.loc[i, col] = patient_scores[j]
                        
                    # 显示匹配统计信息
                    valid_scores = score_df[score_cols[0]].notna().sum()
                    matched_ids = [id for id in all_patient_ids if str(id) in scores_dict]
                    st.info(f"总共{len(all_patient_ids)}个患者，找到{len(scores_dict)}个得分集，成功匹配{valid_scores}个患者得分")
                    
                    # 显示得分表前几行，帮助诊断
                    st.write("患者得分表预览：")
                    st.write(score_df.head(10))

if __name__ == "__main__":
    render()