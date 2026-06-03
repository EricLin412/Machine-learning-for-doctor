import numpy as np
import pandas as pd
from sklearn.feature_selection import (SelectKBest, f_classif, mutual_info_classif,
                                     f_regression, mutual_info_regression,
                                     RFE, SelectFromModel, chi2)
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from mlxtend.feature_selection import SequentialFeatureSelector as SFS
import plotly.express as px
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import PolynomialFeatures
from scipy.stats import spearmanr

class FeatureSelector:
    def __init__(self):
        self.selected_features = None
        self.feature_importance = None
        self.correlation_results = None
        self.mutual_info_results = None
        
    def analyze_correlations(self, X, y, method='pearson', threshold=0.5):
        """分析特征与目标变量的相关性
        
        参数:
            X: 特征矩阵
            y: 目标变量
            method: 'pearson' 或 'spearman'
            threshold: 相关系数阈值
        """
        correlations = {}
        
        # 检查目标变量是否是数值型
        if not pd.api.types.is_numeric_dtype(y):
            # 如果不是数值型，跳过相关性计算
            print("目标变量不是数值型，无法计算相关性")
            return []
            
        for column in X.columns:
            # 检查列是否为数值型
            if not pd.api.types.is_numeric_dtype(X[column]):
                # 跳过非数值型列
                print(f"列 '{column}' 不是数值型，跳过相关性计算")
                continue
                
            try:
                if method.lower() == 'pearson':
                    corr = abs(X[column].corr(y))
                else:  # spearman
                    corr, _ = spearmanr(X[column], y)
                    corr = abs(corr)
                correlations[column] = corr
            except Exception as e:
                print(f"计算列 '{column}' 的相关性时出错: {str(e)}")
                continue
        
        # 计算特征间相关性
        # 只选择数值型列
        numeric_columns = X.select_dtypes(include=['number']).columns
        if len(numeric_columns) > 0:
            if method.lower() == 'pearson':
                corr_matrix = X[numeric_columns].corr()
            else:
                corr_matrix = X[numeric_columns].corr(method='spearman')
        else:
            corr_matrix = pd.DataFrame()
        
        self.correlation_results = {
            'feature_target_corr': correlations,
            'feature_matrix': corr_matrix
        }
        
        # 选择相关性高的特征
        selected_features = [feature for feature, corr in correlations.items() if corr > threshold]
        return selected_features
    
    def analyze_mutual_info(self, X, y, n_neighbors=3):
        """计算特征与目标变量的互信息
        
        参数:
            X: 特征矩阵
            y: 目标变量
            n_neighbors: 计算互信息时的邻居数量
        """
        # 计算互信息分数
        mi_scores = mutual_info_classif(
            X, y,
            discrete_features=False,
            n_neighbors=n_neighbors,
            random_state=42
        )
        
        # 保存结果
        self.mutual_info_results = dict(zip(X.columns, mi_scores))
        
        # 按互信息分数排序特征
        sorted_features = sorted(
            self.mutual_info_results.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return [feature for feature, _ in sorted_features]
    
    def filter_method(self, X, y, method='f_score', k=10):
        """过滤法特征选择
        
        参数:
            method: 'f_score' 或 'mutual_info'
            k: 选择的特征数量
        """
        if method == 'f_score':
            selector = SelectKBest(score_func=f_classif, k=k)
        else:
            selector = SelectKBest(score_func=mutual_info_classif, k=k)
            
        selector.fit(X, y)
        feature_mask = selector.get_support()
        
        # 获取特征重要性分数
        scores = selector.scores_
        self.feature_importance = dict(zip(X.columns, scores))
        
        return X.columns[feature_mask].tolist()
    
    def wrapper_method(self, X, y, method='forward', n_features=None, estimator=None):
        """包装法特征选择
        
        参数:
            X: 特征矩阵
            y: 目标变量
            method: 'forward' 或 'backward'
            n_features: 选择的特征数量
            estimator: 基础模型
        """
        # 检查目标变量的唯一值数量
        unique_classes = np.unique(y)
        if len(unique_classes) < 2:
            return None, None  # 返回 None 以指示错误
        
        # 将目标变量转换为二分类
        y_binary = (y > y.median()).astype(int)
        
        if estimator is None:
            estimator = LogisticRegression(random_state=42)
            
        if n_features is None:
            n_features = X.shape[1] // 2
        
        # 创建SFS对象
        sfs = SFS(
            estimator,
            k_features=n_features,
            forward=(method == 'forward'),
            floating=False,
            scoring='accuracy',
            cv=5,
            n_jobs=-1  # 使用所有CPU核心
        )
        
        # 执行特征选择
        sfs.fit(X, y_binary)
        
        # 获取选择的特征
        selected_features = list(sfs.k_feature_names_)
        
        # 返回选中的特征和交叉验证得分
        return selected_features, sfs.k_score_
    
    def embedded_method(self, X, y, method='lasso', threshold=None):
        """嵌入法特征选择"""
        if method == 'lasso':
            # 使用不同的 alpha 值进行 LASSO 回归
            alphas = np.logspace(-4, 1, 100)  # 生成一系列 alpha 值
            coefs = []
            
            for alpha in alphas:
                lasso = Lasso(alpha=alpha)
                lasso.fit(X, y)
                coefs.append(lasso.coef_)
            
            # 转换为数组
            coefs = np.array(coefs)
            
            # 存储结果用于绘图
            self.lasso_results = {
                'alphas': alphas,
                'coefs': coefs,
                'feature_names': X.columns
            }
            
            # 使用用户指定的 alpha 值进行特征选择
            selected_alpha = 10**threshold if threshold is not None else 0.01
            final_lasso = Lasso(alpha=selected_alpha)
            final_lasso.fit(X, y)
            self.feature_importance = dict(zip(X.columns, np.abs(final_lasso.coef_)))
            
            # 选择非零系数的特征
            selected_features = X.columns[np.abs(final_lasso.coef_) > 0].tolist()
            
            return selected_features
        
        # 将目标变量转换为二分类
        y_binary = (y > y.median()).astype(int)
        
        # 检查类别分布
        unique_classes = np.unique(y_binary)
        if len(unique_classes) < 2:
            # 如果只有一个类别，调整阈值
            if y_binary.mean() == 0:  # 全是0
                y_binary = (y > y.quantile(0.75)).astype(int)  # 使用75%分位数
            else:  # 全是1
                y_binary = (y > y.quantile(0.25)).astype(int)  # 使用25%分位数
        
        try:
            if method == 'rf':
                selector = RandomForestClassifier(n_estimators=100, random_state=42)
                selector.fit(X, y_binary)
                self.feature_importance = dict(zip(X.columns, selector.feature_importances_))
                
                if threshold is None:
                    threshold = np.percentile(list(self.feature_importance.values()), 75)  # 使用75%分位数
                
                selected_features = [feature for feature, importance in self.feature_importance.items() 
                                   if importance > threshold]
                
            elif method == 'rfe':
                estimator = LogisticRegression(random_state=42)
                n_features = threshold if threshold else max(1, X.shape[1]//2)  # 至少选择1个特征
                selector = RFE(estimator, n_features_to_select=n_features)
                selector.fit(X, y_binary)
                self.feature_importance = dict(zip(X.columns, selector.ranking_))
                selected_features = X.columns[selector.support_].tolist()
            
            # 确保至少选择了一个特征
            if not selected_features:
                # 如果没有特征被选中，选择重要性最高的前3个特征
                sorted_features = sorted(self.feature_importance.items(), 
                                      key=lambda x: x[1], 
                                      reverse=(method != 'rfe'))  # RFE中较小的值表示更重要
                selected_features = [feature for feature, _ in sorted_features[:3]]
            
            return selected_features
            
        except Exception as e:
            print(f"特征选择错误: {str(e)}")
            # 返回前5个特征作为后备方案
            return list(X.columns)[:5]
    
    def boruta_method(self, X, y):
        """Boruta特征选择的自定义实现"""
        # 初始化随机森林分类器
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        
        # 获取原始特征数量
        n_features = X.shape[1]
        
        # 创建阴影特征
        X_shadow = X.copy()
        for col in X_shadow.columns:
            X_shadow[col] = np.random.permutation(X_shadow[col].values)
        
        # 合并原始特征和阴影特征
        X_combined = pd.concat([X, X_shadow], axis=1)
        shadow_names = [f"shadow_{col}" for col in X.columns]
        X_combined.columns = list(X.columns) + shadow_names
        
        # 训练随机森林
        rf.fit(X_combined, y)
        
        # 获取特征重要性
        importances = rf.feature_importances_
        
        # 分离原始特征和阴影特征的重要性
        orig_imp = importances[:n_features]
        shadow_imp = importances[n_features:]
        
        # 计算阴影特征的最大重要性
        shadow_max = np.max(shadow_imp)
        
        # 选择重要性大于阴影最大值的特征
        selected_mask = orig_imp > shadow_max
        selected_features = X.columns[selected_mask].tolist()
        
        # 保存特征重要性
        self.feature_importance = dict(zip(X.columns, orig_imp))
        
        return selected_features 

    def visualize_importance(self, importance_dict, title="特征重要性分布"):
        """创建特征重要性可视化
        
        参数:
            importance_dict: 特征重要性字典
            title: 图表标题
        """
        # 将字典转换为DataFrame并排序
        df = pd.DataFrame({
            '特征': list(importance_dict.keys()),
            '重要性': list(importance_dict.values())
        })
        df = df.sort_values('重要性', ascending=True)  # 升序排列，便于从下到上显示
        
        # 计算Z分数
        df['Z分数'] = (df['重要性'] - df['重要性'].mean()) / df['重要性'].std()
        
        # 创建颜色映射
        colors = ['#FF0000' if z < -2 else  # 红色
                  '#FFA500' if -2 <= z < -1 else  # 橙色
                  '#90EE90' if -1 <= z < 1 else  # 浅绿色
                  '#008000' if 1 <= z < 2 else  # 深绿色
                  '#006400' for z in df['Z分数']]  # 更深的绿色
        
        # 创建图表
        fig = px.bar(
            df,
            x='Z分数',
            y='特征',
            orientation='h',  # 水平条形图
            title=title
        )
        
        # 更新图表样式
        fig.update_traces(
            marker_color=colors,
            marker_line_color='rgb(8,48,107)',
            marker_line_width=0.5,
            opacity=0.8
        )
        
        fig.update_layout(
            xaxis_title="重要性 (Z分数)",
            yaxis_title="特征",
            showlegend=False,
            xaxis=dict(showgrid=True),
            yaxis=dict(showgrid=True),
            plot_bgcolor='white'
        )
        
        # 添加垂直参考线
        fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5)
        fig.add_vline(x=-1, line_dash="dash", line_color="gray", opacity=0.3)
        fig.add_vline(x=1, line_dash="dash", line_color="gray", opacity=0.3)
        fig.add_vline(x=-2, line_dash="dash", line_color="gray", opacity=0.3)
        fig.add_vline(x=2, line_dash="dash", line_color="gray", opacity=0.3)
        
        return fig 

    def variance_threshold(self, X, threshold=0.0):
        """方差阈值法选择特征"""
        selector = VarianceThreshold(threshold=threshold)
        selector.fit(X)
        
        # 保存特征重要性
        self.feature_importance = selector.variances_
        
        # 获取选中的特征
        selected_features = X.columns[selector.get_support()].tolist()
        return selected_features
    
    def correlation_filter(self, X, y, threshold=0.5):
        """相关系数法选择特征"""
        # 计算相关系数
        correlations = []
        for column in X.columns:
            corr = abs(X[column].corr(y))
            correlations.append(corr)
        
        # 保存特征重要性
        self.feature_importance = np.array(correlations)
        
        # 选择相关系数大于阈值的特征
        selected_features = X.columns[self.feature_importance > threshold].tolist()
        return selected_features
    
    def statistical_filter(self, X, y, method='f_score', k=10):
        """统计检验过滤"""
        X_processed = X.copy()
        
        if method == 'chi2':
            for column in X_processed.columns:
                min_val = X_processed[column].min()
                if min_val < 0:
                    X_processed[column] = X_processed[column] - min_val + 1e-3
        
        score_func = {
            'chi2': chi2,
            'f_score': f_classif,
            'mutual_info': mutual_info_classif
        }[method]
        
        try:
            selector = SelectKBest(score_func=score_func, k=k)
            selector.fit(X_processed, y)
            
            # 创建特征得分Series
            scores = pd.Series(selector.scores_, index=X.columns)
            self.feature_importance = dict(zip(X.columns, selector.scores_))
            
            return X.columns[selector.get_support()].tolist(), scores
            
        except Exception as e:
            print(f"特征选择错误: {str(e)}")
            print("对于卡方检验，请确保所有特征值非负且目标变量为分类变量")
            return list(X.columns)[:k], pd.Series(np.zeros(len(X.columns)), index=X.columns)
    
    def plot_variance_distribution(self, X, color="#1f77b4", opacity=0.7, show_grid=True):
        """绘制特征方差分布图"""
        variances = X.var()
        df = pd.DataFrame({
            '特征': variances.index,
            '方差': variances.values
        }).sort_values('方差', ascending=True)
        
        fig = px.bar(
            df,
            x='方差',
            y='特征',
            orientation='h',
            title='特征方差分布'
        )
        
        fig.update_traces(
            marker_color=color,
            opacity=opacity
        )
        
        fig.update_layout(
            showlegend=False,
            xaxis_title="方差",
            yaxis_title="特征",
            plot_bgcolor='white',
            xaxis=dict(showgrid=show_grid),
            yaxis=dict(showgrid=show_grid)
        )
        
        return fig
    
    def plot_correlation_matrix(self, X, y, colorscale='RdBu_r', show_grid=True, show_values=False):
        """绘制相关性热力图"""
        data = X.copy()
        data['target'] = y
        
        corr_matrix = data.corr()
        
        fig = px.imshow(
            corr_matrix,
            title='特征相关性热力图',
            color_continuous_scale=colorscale,
            aspect='auto'
        )
        
        if show_values:
            # 添加数值标注
            for i in range(len(corr_matrix.index)):
                for j in range(len(corr_matrix.columns)):
                    fig.add_annotation(
                        x=j,
                        y=i,
                        text=f"{corr_matrix.iloc[i, j]:.2f}",
                        showarrow=False,
                        font=dict(color="white" if abs(corr_matrix.iloc[i, j]) > 0.5 else "black")
                    )
        
        fig.update_layout(
            xaxis_title="特征",
            yaxis_title="特征",
            coloraxis_colorbar_title="相关系数",
            xaxis=dict(showgrid=show_grid),
            yaxis=dict(showgrid=show_grid)
        )
        
        return fig
    
    def plot_feature_importance(self, color="#1f77b4", opacity=0.7, show_grid=True, ascending=True):
        """绘制特征重要性排序图"""
        if not self.feature_importance:
            return None
            
        df = pd.DataFrame({
            '特征': list(self.feature_importance.keys()),
            '重要性分数': list(self.feature_importance.values())
        }).sort_values('重要性分数', ascending=ascending)
        
        fig = px.bar(
            df,
            x='重要性分数',
            y='特征',
            orientation='h',
            title='特征重要性排序'
        )
        
        fig.update_traces(
            marker_color=color,
            opacity=opacity
        )
        
        fig.update_layout(
            showlegend=False,
            xaxis_title="重要性分数",
            yaxis_title="特征",
            plot_bgcolor='white',
            xaxis=dict(showgrid=show_grid),
            yaxis=dict(showgrid=show_grid)
        )
        
        return fig 

    def select_features(self, X, y, method='mutual_info', k=10):
        """特征选择主方法"""
        if method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_classif, k=k)
            selector.fit(X, y)
            self.feature_importance = selector.scores_
        
        elif method == 'rfe':
            base_estimator = RandomForestClassifier(n_estimators=100, random_state=42)
            selector = RFE(estimator=base_estimator, n_features_to_select=k)
            selector.fit(X, y)
            self.feature_importance = selector.ranking_
        
        else:
            raise ValueError(f"不支持的特征选择方法: {method}")
        
        selected_features = X.columns[selector.get_support()].tolist()
        return selected_features
    
    def log_transform(self, data, columns):
        """对数变换"""
        result = data.copy()
        for col in columns:
            if (result[col] > 0).all():
                result[col] = np.log(result[col])
            else:
                result[col] = np.log(result[col] - result[col].min() + 1)
        return result
    
    def polynomial_features(self, data, columns, degree=2):
        """多项式特征"""
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        
        # 对选定列进行多项式转换
        poly_features = poly.fit_transform(data[columns])
        feature_names = poly.get_feature_names_out(columns)
        
        # 创建新的DataFrame
        poly_df = pd.DataFrame(
            poly_features,
            columns=feature_names,
            index=data.index
        )
        
        # 合并原始数据和多项式特征
        result = pd.concat([
            data.drop(columns=columns),
            poly_df
        ], axis=1)
        
        return result
    
    def binning(self, data, columns, n_bins=5):
        """数据分箱"""
        result = data.copy()
        for col in columns:
            result[f"{col}_binned"] = pd.qcut(
                result[col],
                q=n_bins,
                labels=[f"bin_{i}" for i in range(n_bins)]
            )
        return result
    
    def create_feature(self, data, columns, operation, new_name):
        """创建新特征"""
        if len(columns) < 2:
            raise ValueError("需要至少两个特征进行组合")
        
        result = data.copy()
        if operation == "加法":
            result[new_name] = result[columns].sum(axis=1)
        elif operation == "乘法":
            result[new_name] = result[columns].prod(axis=1)
        elif operation == "除法":
            result[new_name] = result[columns[0]] / result[columns[1]]
        elif operation == "减法":
            result[new_name] = result[columns[0]] - result[columns[1]]
        else:
            raise ValueError(f"不支持的操作: {operation}")
        
        return result