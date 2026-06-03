import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    precision_score, recall_score, 
    f1_score, accuracy_score, roc_auc_score
)

def render():
    """渲染模型训练页面"""
    st.header("模型训练")
    
    # 检查特征选择是否已完成
    if 'X' not in st.session_state or 'y' not in st.session_state:
        st.warning("请先完成特征选择！")
        return
        
    if st.session_state.X is not None and st.session_state.y is not None:
        # 使用特征选择后的数据
        X = st.session_state.X
        y = st.session_state.y
        
        # 显示当前使用的特征
        st.info(f"正在使用已选择的 {len(X.columns)} 个特征进行模型训练: {', '.join(X.columns.tolist())}")
        
        # 训练设置
        col1, col2 = st.columns(2)
        with col1:
            model_type = st.selectbox(
                "选择模型类型",
                ["逻辑回归", "随机森林分类器", "梯度提升分类器", "支持向量机分类器"],
                key="model_type_select"
            )
            
            validation_method = st.radio(
                "选择验证方法",
                ["简单拆分", "交叉验证"],
                key="validation_method"
            )
        
        with col2:
            # 只在随机森林和梯度提升分类器中显示随机种子
            if model_type in ["随机森林分类器", "梯度提升分类器"]:
                random_state = st.number_input(
                    "随机种子",
                    0, 100, 42,
                    key="random_state_input"
                )
            else:
                random_state = 42
            
            if validation_method == "简单拆分":
                test_size = st.slider(
                    "测试集比例",
                    0.1, 0.4, 0.2, 0.05,
                    key="test_size_slider"
                )
            else:  # 交叉验证
                cv_folds = st.slider(
                    "交叉验证折数",
                    3, 10, 5,
                    key="cv_folds_slider"
                )
        
        if st.button("开始训练", key="train_button"):
            with st.spinner("正在训练模型，请稍候..."):
                if validation_method == "简单拆分":
                    # 数据分割
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, random_state=random_state
                    )
                    
                    # 训练模型
                    params = {'random_state': random_state} if model_type in ["随机森林分类器", "梯度提升分类器"] else None
                    model = st.session_state.model_trainer.train(
                        X_train, y_train,
                        model_type=model_type,
                        params=params
                    )
                    
                    # 显示训练结果
                    display_split_results(model, X_train, X_test, y_train, y_test)
                else:
                    # 交叉验证
                    params = {'random_state': random_state} if model_type in ["随机森林分类器", "梯度提升分类器"] else None
                    cv_results = st.session_state.model_trainer.cross_validate(
                        X, y,
                        model_type=model_type,
                        cv=cv_folds,
                        params=params
                    )
                    display_cv_results(cv_results)
    else:
        st.warning("请先完成特征选择！")

def display_split_results(model, X_train, X_test, y_train, y_test):
    """显示简单拆分的训练结果"""
    st.subheader("模型评估结果")
    
    # 获取预测结果
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    y_train_proba = model.predict_proba(X_train)[:, 1]
    y_test_proba = model.predict_proba(X_test)[:, 1]
    
    # 创建三列布局
    st.write("### 评估指标")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("#### 训练集")
        display_metrics(y_train, y_train_pred, y_train_proba)
        display_confusion_matrix(y_train, y_train_pred, "训练集混淆矩阵", "train")
    
    with col2:
        st.write("#### 测试集")
        display_metrics(y_test, y_test_pred, y_test_proba)
        display_confusion_matrix(y_test, y_test_pred, "测试集混淆矩阵", "test")
    
    # 基本可视化
    st.write("### 性能曲线")
    
    tab1, tab2, tab3, tab4 = st.tabs(["ROC曲线", "PR曲线", "阈值曲线", "概率分布"])
    
    with tab1:
        # 显示ROC曲线
        fig_roc = plot_roc_curves(
            y_train, y_train_proba,
            y_test, y_test_proba
        )
        st.plotly_chart(fig_roc, use_container_width=True, key="roc_curve")
    
    with tab2:
        # 显示PR曲线
        fig_pr = plot_pr_curves(
            y_train, y_train_proba,
            y_test, y_test_proba
        )
        st.plotly_chart(fig_pr, use_container_width=True, key="pr_curve")
    
    with tab3:
        # 显示阈值对精确率、召回率和F1的影响
        fig_threshold = plot_threshold_curves(y_test, y_test_proba)
        st.plotly_chart(fig_threshold, use_container_width=True, key="threshold_curve")
        
    with tab4:
        # 显示概率分布
        fig_prob = plot_probability_distributions(y_test, y_test_proba)
        st.plotly_chart(fig_prob, use_container_width=True, key="prob_distribution")
    
    # 显示预测结果表格
    st.write("### 样本预测详情")
    
    # 创建预测结果表格
    results_df = pd.DataFrame({
        '实际值': y_test,
        '预测值': y_test_pred,
        '预测概率': y_test_proba.round(4)
    })
    
    # 添加预测状态（正确/错误）
    results_df['预测状态'] = (results_df['实际值'] == results_df['预测值']).map({True: '✓ 正确', False: '✗ 错误'})
    
    # 显示部分预测结果
    with st.expander("查看样本预测详情（前20条）"):
        st.dataframe(results_df.head(20).style.apply(
            lambda x: ['background-color: #CCFFCC' if x['预测状态'] == '✓ 正确' else 'background-color: #FFCCCC' for _ in x],
            axis=1
        ))
    
    # 划分错误分析类别
    fp_mask = (results_df['实际值'] == 0) & (results_df['预测值'] == 1)
    fn_mask = (results_df['实际值'] == 1) & (results_df['预测值'] == 0)
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("#### 假阳性样本 (FP)")
        st.dataframe(results_df[fp_mask].head(10))
    with col2:
        st.write("#### 假阴性样本 (FN)")
        st.dataframe(results_df[fn_mask].head(10))

def display_metrics(y_true, y_pred, y_proba):
    """显示评估指标"""
    metrics = {
        "准确率 (Accuracy)": accuracy_score(y_true, y_pred),
        "精确率 (Precision)": precision_score(y_true, y_pred),
        "召回率 (Recall)": recall_score(y_true, y_pred),
        "F1分数": f1_score(y_true, y_pred),
        "AUC分数": roc_auc_score(y_true, y_proba)
    }
    
    # 创建指标表格
    metrics_df = pd.DataFrame({
        "指标": list(metrics.keys()),
        "值": [f"{v:.4f}" for v in metrics.values()]
    })
    st.table(metrics_df)

def display_confusion_matrix(y_true, y_pred, title, key_prefix=""):
    """显示混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=["预测负例", "预测正例"],
        y=["实际负例", "实际正例"],
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 20},
        colorscale="RdBu"
    ))
    
    fig.update_layout(
        title=title,
        height=300,
        width=300,
        showlegend=False
    )
    
    st.plotly_chart(fig, key=f"{key_prefix}_confusion_matrix")

def plot_roc_curves(y_train, y_train_proba, y_test, y_test_proba):
    """绘制ROC曲线"""
    # 计算ROC曲线
    fpr_train, tpr_train, _ = roc_curve(y_train, y_train_proba)
    fpr_test, tpr_test, _ = roc_curve(y_test, y_test_proba)
    
    # 计算AUC
    auc_train = auc(fpr_train, tpr_train)
    auc_test = auc(fpr_test, tpr_test)
    
    # 创建图形
    fig = go.Figure()
    
    # 添加训练集曲线
    fig.add_trace(go.Scatter(
        x=fpr_train, y=tpr_train,
        name=f'训练集 (AUC = {auc_train:.4f})',
        mode='lines'
    ))
    
    # 添加测试集曲线
    fig.add_trace(go.Scatter(
        x=fpr_test, y=tpr_test,
        name=f'测试集 (AUC = {auc_test:.4f})',
        mode='lines'
    ))
    
    # 添加对角线
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        name='随机猜测',
        mode='lines',
        line=dict(dash='dash', color='gray')
    ))
    
    fig.update_layout(
        title="ROC曲线",
        xaxis_title="假阳性率",
        yaxis_title="真阳性率",
        height=500,
        showlegend=True
    )
    
    return fig

def plot_pr_curves(y_train, y_train_proba, y_test, y_test_proba):
    """绘制PR曲线"""
    # 计算PR曲线
    precision_train, recall_train, _ = precision_recall_curve(y_train, y_train_proba)
    precision_test, recall_test, _ = precision_recall_curve(y_test, y_test_proba)
    
    # 计算平均精确率
    ap_train = average_precision_score(y_train, y_train_proba)
    ap_test = average_precision_score(y_test, y_test_proba)
    
    # 创建图形
    fig = go.Figure()
    
    # 添加训练集曲线
    fig.add_trace(go.Scatter(
        x=recall_train, y=precision_train,
        name=f'训练集 (AP = {ap_train:.4f})',
        mode='lines',
        line=dict(color='blue', width=2)
    ))
    
    # 添加测试集曲线
    fig.add_trace(go.Scatter(
        x=recall_test, y=precision_test,
        name=f'测试集 (AP = {ap_test:.4f})',
        mode='lines',
        line=dict(color='red', width=2)
    ))
    
    fig.update_layout(
        title="精确率-召回率曲线",
        xaxis_title="召回率",
        yaxis_title="精确率",
        height=500,
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.05]),
        showlegend=True,
        template="plotly_white",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5
        )
    )
    
    return fig

def plot_threshold_curves(y_test, y_test_proba):
    """绘制阈值对精确率、召回率和F1的影响"""
    thresholds = np.linspace(0.01, 0.99, 99)
    precision_scores = []
    recall_scores = []
    f1_scores = []
    
    for threshold in thresholds:
        y_pred = (y_test_proba >= threshold).astype(int)
        precision_scores.append(precision_score(y_test, y_pred))
        recall_scores.append(recall_score(y_test, y_pred))
        f1_scores.append(f1_score(y_test, y_pred))
    
    # 创建图形
    fig = go.Figure()
    
    # 添加精确率曲线
    fig.add_trace(go.Scatter(
        x=thresholds, y=precision_scores,
        name='精确率',
        mode='lines',
        line=dict(color='blue', width=2)
    ))
    
    # 添加召回率曲线
    fig.add_trace(go.Scatter(
        x=thresholds, y=recall_scores,
        name='召回率',
        mode='lines',
        line=dict(color='red', width=2)
    ))
    
    # 添加F1分数曲线
    fig.add_trace(go.Scatter(
        x=thresholds, y=f1_scores,
        name='F1分数',
        mode='lines',
        line=dict(color='green', width=2)
    ))
    
    # 找到F1最大的阈值
    max_f1_idx = np.argmax(f1_scores)
    max_f1_threshold = thresholds[max_f1_idx]
    max_f1 = f1_scores[max_f1_idx]
    
    # 添加最佳F1的点
    fig.add_trace(go.Scatter(
        x=[max_f1_threshold],
        y=[max_f1],
        name=f'最佳F1 ({max_f1:.4f} @ {max_f1_threshold:.2f})',
        mode='markers',
        marker=dict(color='orange', size=10, symbol='star')
    ))
    
    fig.update_layout(
        title="阈值对模型性能的影响",
        xaxis_title="预测阈值",
        yaxis_title="得分",
        height=500,
        showlegend=True,
        template="plotly_white",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5
        )
    )
    
    return fig

def plot_probability_distributions(y_test, y_test_proba):
    """绘制不同类别的概率分布"""
    # 创建DataFrame
    df = pd.DataFrame({
        '实际类别': y_test,
        '预测概率': y_test_proba
    })
    
    # 创建图形
    fig = go.Figure()
    
    # 添加阳性样本的分布
    pos_probs = df[df['实际类别'] == 1]['预测概率']
    fig.add_trace(go.Histogram(
        x=pos_probs,
        name='阳性样本',
        marker_color='rgba(0, 128, 0, 0.6)',
        nbinsx=30,
        histnorm='probability'
    ))
    
    # 添加阴性样本的分布
    neg_probs = df[df['实际类别'] == 0]['预测概率']
    fig.add_trace(go.Histogram(
        x=neg_probs,
        name='阴性样本',
        marker_color='rgba(255, 0, 0, 0.6)',
        nbinsx=30,
        histnorm='probability'
    ))
    
    fig.update_layout(
        title="预测概率分布",
        xaxis_title="预测为阳性的概率",
        yaxis_title="频率",
        height=500,
        showlegend=True,
        template="plotly_white",
        barmode='overlay',
        bargap=0.1,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5
        ),
        xaxis=dict(range=[0, 1])
    )
    
    return fig

def display_cv_results(cv_results):
    """显示交叉验证结果"""
    
    # 显示交叉验证指标摘要
    st.subheader('交叉验证结果')
    
    # 计算平均值和标准差
    cv_summary = pd.DataFrame({
        '指标': [
            '准确率 (Accuracy)',
            '精确率 (Precision)',
            '召回率 (Recall)',
            'F1分数',
            'AUC分数'
        ],
        '训练集': [
            f"{cv_results['train_accuracy'].mean():.4f} ± {cv_results['train_accuracy'].std():.4f}",
            f"{cv_results['train_precision'].mean():.4f} ± {cv_results['train_precision'].std():.4f}",
            f"{cv_results['train_recall'].mean():.4f} ± {cv_results['train_recall'].std():.4f}",
            f"{cv_results['train_f1'].mean():.4f} ± {cv_results['train_f1'].std():.4f}",
            f"{cv_results['train_roc_auc'].mean():.4f} ± {cv_results['train_roc_auc'].std():.4f}"
        ],
        '验证集': [
            f"{cv_results['test_accuracy'].mean():.4f} ± {cv_results['test_accuracy'].std():.4f}",
            f"{cv_results['test_precision'].mean():.4f} ± {cv_results['test_precision'].std():.4f}",
            f"{cv_results['test_recall'].mean():.4f} ± {cv_results['test_recall'].std():.4f}",
            f"{cv_results['test_f1'].mean():.4f} ± {cv_results['test_f1'].std():.4f}",
            f"{cv_results['test_roc_auc'].mean():.4f} ± {cv_results['test_roc_auc'].std():.4f}"
        ]
    })
    
    st.table(cv_summary)
    
    # 使用选项卡显示不同的可视化
    tab1, tab2, tab3 = st.tabs(["ROC曲线", "指标分布", "平均混淆矩阵"])
    
    with tab1:
        # 添加ROC曲线可视化
        fig_roc = go.Figure()
        
        # 添加随机猜测的对角线
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            line=dict(color='navy', dash='dash'),
            name='随机猜测'
        ))
        
        # 为每一折计算ROC曲线
        mean_fpr = np.linspace(0, 1, 100)
        tprs = []
        aucs = []
        
        for i, estimator in enumerate(cv_results['estimator']):
            # 获取验证集的预测概率
            y_test = cv_results[f'test_y'][i]
            y_pred_proba = estimator.predict_proba(cv_results[f'test_X'][i])[:, 1]
            
            # 计算ROC曲线
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            auc_score = auc(fpr, tpr)
            aucs.append(auc_score)
            
            # 插值到统一的FPR点
            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            tprs.append(interp_tpr)
            
            # 添加每一折的ROC曲线
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode='lines',
                line=dict(dash='dash', width=1, color='rgba(128, 128, 128, 0.4)'),
                name=f'第{i+1}折 (AUC = {auc_score:.3f})',
                showlegend=True
            ))
        
        # 计算平均ROC曲线
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        mean_auc = np.mean(aucs)
        std_auc = np.std(aucs)
        
        # 添加平均ROC曲线
        fig_roc.add_trace(go.Scatter(
            x=mean_fpr,
            y=mean_tpr,
            mode='lines',
            line=dict(color='red', width=3),
            name=f'平均ROC (AUC = {mean_auc:.3f} ± {std_auc:.3f})',
            showlegend=True
        ))
        
        # 添加置信区间
        std_tpr = np.std(tprs, axis=0)
        tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
        tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
        
        fig_roc.add_trace(go.Scatter(
            x=np.concatenate([mean_fpr, mean_fpr[::-1]]),
            y=np.concatenate([tprs_upper, tprs_lower[::-1]]),
            fill='toself',
            fillcolor='rgba(255, 0, 0, 0.1)',
            line=dict(color='rgba(255, 0, 0, 0)'),
            name='95% 置信区间',
            showlegend=True
        ))
        
        fig_roc.update_layout(
            title='交叉验证ROC曲线',
            xaxis_title='假正率',
            yaxis_title='真正率',
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            showlegend=True,
            template="plotly_white",
            legend=dict(
                orientation="v",
                yanchor="bottom",
                y=0.01,
                xanchor="right",
                x=0.99
            )
        )
        st.plotly_chart(fig_roc, use_container_width=True)
        
    with tab2:
        # 显示各项指标在不同折中的分布
        metrics = {
            '准确率': (cv_results['train_accuracy'], cv_results['test_accuracy']),
            '精确率': (cv_results['train_precision'], cv_results['test_precision']),
            '召回率': (cv_results['train_recall'], cv_results['test_recall']),
            'F1分数': (cv_results['train_f1'], cv_results['test_f1']),
            'AUC': (cv_results['train_roc_auc'], cv_results['test_roc_auc'])
        }
        
        # 创建一个多指标图表
        fig_metrics = go.Figure()
        
        for i, (metric_name, (train_values, test_values)) in enumerate(metrics.items()):
            # 添加训练集箱线图
            fig_metrics.add_trace(go.Box(
                y=train_values,
                name=f'训练 {metric_name}',
                boxmean=True,
                marker_color='rgba(0, 0, 255, 0.7)'
            ))
            
            # 添加测试集箱线图
            fig_metrics.add_trace(go.Box(
                y=test_values,
                name=f'验证 {metric_name}',
                boxmean=True,
                marker_color='rgba(255, 0, 0, 0.7)'
            ))
            
        fig_metrics.update_layout(
            title='交叉验证指标分布',
            yaxis_title='得分',
            boxmode='group',
            showlegend=True,
            template="plotly_white",
            yaxis=dict(range=[0, 1]),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="center",
                x=0.5
            )
        )
        
        st.plotly_chart(fig_metrics, use_container_width=True)
        
        # 显示每折的详细指标表格
        with st.expander("查看每折详细指标"):
            fold_data = []
            for i in range(len(cv_results['estimator'])):
                fold_data.append({
                    '折': i+1,
                    '训练准确率': f"{cv_results['train_accuracy'][i]:.4f}",
                    '验证准确率': f"{cv_results['test_accuracy'][i]:.4f}",
                    '训练F1': f"{cv_results['train_f1'][i]:.4f}",
                    '验证F1': f"{cv_results['test_f1'][i]:.4f}",
                    '训练AUC': f"{cv_results['train_roc_auc'][i]:.4f}",
                    '验证AUC': f"{cv_results['test_roc_auc'][i]:.4f}"
                })
            
            fold_df = pd.DataFrame(fold_data)
            st.dataframe(fold_df, use_container_width=True)
    
    with tab3:
        # 计算平均混淆矩阵
        fold_cms = []
        for i, estimator in enumerate(cv_results['estimator']):
            y_test = cv_results[f'test_y'][i]
            y_pred = estimator.predict(cv_results[f'test_X'][i])
            cm = confusion_matrix(y_test, y_pred)
            fold_cms.append(cm)
        
        avg_cm = np.mean(fold_cms, axis=0)
        
        # 创建混淆矩阵热图
        fig_cm = go.Figure(data=go.Heatmap(
            z=avg_cm,
            x=["预测负例", "预测正例"],
            y=["实际负例", "实际正例"],
            text=avg_cm.round(1),
            texttemplate="%{text}",
            textfont={"size": 20},
            colorscale="RdBu_r"
        ))
        
        fig_cm.update_layout(
            title="平均混淆矩阵",
            height=450,
            width=450,
            showlegend=False,
            template="plotly_white"
        )
        
        # 居中显示
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.plotly_chart(fig_cm)