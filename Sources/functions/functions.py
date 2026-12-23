import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency as ch_ctg
import matplotlib.pyplot as plt
plt.rc('font', size=8)
import seaborn as sns
sns.set_theme()
import plotly.express as px
import ipywidgets as widgets
from IPython.display import display
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
import io
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import LabelEncoder
import os

# # Charger le contenu du fichier CSS
# def load_css(file_path):
#     with open(file_path, "r") as f:
#         return f.read()

# Déclaration types de variables
NUMERIC_DTYPES = ['int32','int64', 'float64']
CATEGORICAL_DTYPE = ['object', 'string', 'category']
var_cible = 'deposit'

# Fonctions utilisées
# Créer un masque de coins arrondis
def rounded_corners(image, radius):
    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle([(0, 0), image.size], fill=255, radius=radius)
    result = ImageOps.fit(image, mask.size)
    result.putalpha(mask)
    return result


def first_infos(df):
    """
    Affiche les premières informations essentielles sur le jeu de données.

    :param df: DataFrame, le jeu de données à analyser.
    """
    result = {
        "Premiers détails": [
            "Nb lignes",
            "Nb variables",
            "Nb variables catégorielles",
            "Nb variables numériques",
            "Nb doublons",
            "Nb de NaN"
        ],
        "Volumétrie": [
            len(df),
            len(df.columns),
            len(df.select_dtypes(include=['object', 'string', 'category']).columns),
            len(df.select_dtypes(include=["int64","float64"]).columns),
            df.duplicated().sum(),
            df.isna().sum().sum()
        ]
    }
    
    return result

def summarizing(df):
    """
    Résume les informations essentielles sur chaque variable du jeu de données.

    :param df: DataFrame, le jeu de données à analyser.
    :return: DataFrame, un résumé des variables.
    """
    table = pd.DataFrame(
        index=df.columns,
        columns=['type_info', 'nb_unique_values', 'list_unique_values', '%_NA',"mean_or_mode", "flag"])
    table['type_info'] = df.dtypes.values
    table['%_NA'] = df.isna().sum().values / len(df)
    table['nb_unique_values'] = df.nunique().values

    get_list_unique_values = lambda col: np.sort(col.unique()) if col.nunique() < 6 else "Too many categories..." if col.dtypes in ["O",'Categorical'] else "Too many values..."

    get_mean_mode = lambda col: col.mode()[0] if col.dtypes in ["O",'category'] else round(col.mean(), 2)

    def alerts(colonne, thresh_na=0.25, thresh_balance=0.8):
        if (colonne.isna().sum() / len(df)) > thresh_na:
            return "Too many missing values ! "
        elif colonne.value_counts(normalize=True).values[0] > thresh_balance:
            return "It's imbalanced !"
        else:
            return "Nothing to report"

    table['list_unique_values'] = df.apply(get_list_unique_values)
    table['mean_or_mode'] = df.apply(get_mean_mode)
    table['flag'] = df.apply(alerts)
    print("\n\033[1mRésumé des variables\033[0m\n")
    return table

def infos_num_var(df):
    """
    Affiche un résumé des variables numériques du jeu de données.

    :param df: DataFrame, le jeu de données à analyser.
    """
    print("\n \033[1m Résumé des variables numériques\033[0m")
    print("\n \033[1m      1- Déscription\033[0m")
    display(df.describe().astype(int))
    print("\n \033[1m      2- Corrélation (%)\033[0m\n")
    # display(round(df.select_dtypes(include=["int64","float64"]).corr()*100,1))
    fig, ax = plt.subplots(figsize = (15,15))
    sns.heatmap(df.select_dtypes(include=NUMERIC_DTYPES).corr().round(2), annot = True, ax = ax, cmap = "Reds")
    plt.show()

def format_percent(x):
    return '{:.1f}%'.format(x)

def infos_num_var_st(df):
    """
    Affiche un résumé des variables numériques du jeu de données.

    :param df: DataFrame, le jeu de données à analyser.
    """
    st.markdown("\n **Description**")
    st.table(df.describe().astype(int))
    st.markdown("\n **Corrélation (%)**\n")
    fig, ax = plt.subplots(figsize = (4,2))
    heatmap = sns.heatmap((df.select_dtypes(include=NUMERIC_DTYPES).corr()) * 100, 
                      fmt='.1f', 
                      annot=True, 
                      ax=ax, 
                      cmap="Reds",
                      annot_kws={"fontsize": 8},  # Ajustez la taille de la police des annotations
                      xticklabels=True, yticklabels=True)  # Affichage des étiquettes sur les axes x et y

    # Réduction de la taille de la police des étiquettes sur les axes x et y
    heatmap.set_xticklabels(heatmap.get_xticklabels(), fontsize=8)  # Ajustez la taille de la police des étiquettes sur l'axe x
    heatmap.set_yticklabels(heatmap.get_yticklabels(), fontsize=8)  # Ajustez la taille de la police des étiquettes sur l'axe y
    st.pyplot(fig)   

def infos_cat_var(df):
    """
    Affiche un résumé des variables catégorielles du jeu de données.

    :param df: DataFrame, le jeu de données à analyser.
    :return: DataFrame, un résumé des statistiques descriptives pour les variables catégorielles.
    """
    print("\n \033[1m Résumé des variables catégorielles\033[0m \n")
    return df.describe(exclude=np.number)

def infos_cat_var_st(df):
    """
    Affiche un résumé des variables catégorielles du jeu de données.

    :param df: DataFrame, le jeu de données à analyser.
    :return: DataFrame, un résumé des statistiques descriptives pour les variables catégorielles.
    """
    # st.write("\n **Résumé des variables catégorielles** \n")
    st.table(df.describe(exclude=np.number))

def test_stat(df, var_cible ,alpha):
    """
    Effectue des tests statistiques sur les toutes les variables par rapport à une variable cible.

    :param df: DataFrame, le jeu de données.
    :param var_cible: str, le nom de la variable cible.
    :param alpha: float, le niveau de signification.
    :return: DataFrame, un tableau contenant les résultats des tests statistiques.
    """
    print(f"\n \033[1m Tests statistiques de liaison entre chaque variable et la variable cible {var_cible}\033[0m \n")
    df_other = df.drop(var_cible, axis=1)

    table = pd.DataFrame(index=df_other.columns, columns=['type_var', 'type_test', 'alpha','p_value', f'Liaison_avec_{var_cible}'])
    
    for col in df_other.columns:
        dt = None
        type_var = None
        type_test = None
        p_value = 0
        conclusion = None

        if df_other[col].dtype in NUMERIC_DTYPES:
            dt = df_other[col].dtype
            type_var = "num"
            type_test = 'anova'
            formula = f'{col} ~ {var_cible}'
            result = smf.ols(formula, data=df).fit()
            test = sm.stats.anova_lm(result)
            p_value = test.loc[var_cible, 'PR(>F)']
            conclusion = "yes" if p_value < alpha else "no"

        elif df_other[col].dtype in CATEGORICAL_DTYPE:
            dt = df_other[col].dtype
            type_var = "cat"
            type_test = 'chi2'
            ct = pd.crosstab(df[col], df[var_cible])
            test = ch_ctg(ct)
            p_value = test[1]
            conclusion = "yes" if p_value < alpha else "no"

        # table.loc[col, 'dt'] = dt
        table.loc[col, 'type_var'] = type_var
        table.loc[col, 'type_test'] = type_test
        table.loc[col, 'alpha'] = alpha
        table.loc[col, 'p_value'] = '{:0.2e}'.format(p_value)
        table.loc[col, f'Liaison_avec_{var_cible}'] = conclusion

    return table

def sampling(df, nb):
     """
    Effectue un échantillonnage aléatoire du DataFrame.

    :param df: DataFrame, le jeu de données initial.
    :param nb: int, le nombre d'échantillons à sélectionner.
    :return: DataFrame, un échantillon aléatoire du DataFrame initial.
    """
     print(f"\n★★★★★★★★★★★★★★★★★★★★★★★★★★★ \033[1mData initiale (random {nb})\033[0m ★★★★★★★★★★★★★★★★★★★★★★★★★★★\n")
     return df.sample(nb)

def graph_analysis_cat(df, selected_column, var_cible):
    """
    Effectue des analyses graphiques des variables catégorielles par rapport à une variable cible.

    :param df: DataFrame, le jeu de données.
    :param selected_column: str, le nom de la colonne sélectionnée.
    :param var_cible: str, le nom de la variable cible.
    """
    print('\n Analyses graphiques de variable catégorielle')

    # Utilisation de la colonne sélectionnée
    var_cat = df[selected_column]

    for i, col_name in enumerate([selected_column]) :
        print(f"\n  {i+1}.a- Résumé des valeurs de la variable {col_name} + vs variable cible {var_cible}")

        result_category = pd.crosstab(var_cat, df[var_cible], margins=True).reset_index()

        # % Colonne
        result_cat_percentage = pd.crosstab(var_cat, df[var_cible], normalize='columns', margins=True).reset_index()
        result_cat_percentage.loc[:, result_cat_percentage.dtypes == 'float64'] = (result_cat_percentage.loc[:, result_cat_percentage.dtypes == 'float64'] * 100).round(1).astype(str) + '%'
        result_cat_percentage.columns = ['%_col_' + col_name if i > 0 else col_name for i, col_name in enumerate(result_cat_percentage.columns)]
        result_category = pd.merge(result_category, result_cat_percentage, on=col_name)

        # % ligne
        result_cat_percentage = pd.crosstab(var_cat, df[var_cible], normalize='index', margins=True).reset_index()
        result_cat_percentage.loc[:, result_cat_percentage.dtypes == 'float64'] = (result_cat_percentage.loc[:, result_cat_percentage.dtypes == 'float64'] * 100).round(1).astype(str) + '%'
        result_cat_percentage.columns = ['%_row_' + col_name if i > 0 else col_name for i, col_name in enumerate(result_cat_percentage.columns)]
        result_category = pd.merge(result_category, result_cat_percentage, on=col_name)

        # result_category = result_category.sort_values(by='All', ascending=False)
        display(result_category)

        print(f"\n  {i+1}.b- Distribution de la variable {col_name}")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4))

        order = sorted(df[selected_column].unique())
        sorted_df = df.sort_values(by=selected_column, key=lambda x: x.map({val: i for i, val in enumerate(order)}))

        if var_cat.nunique() >= 4 :
            sns.histplot(y=selected_column, data=sorted_df, ax=ax1)
            ax1.set_title(f'Distribution {col_name}')
        else :
            var_cat.value_counts().plot.pie(autopct='%1.1f%%', startangle=90, ax=ax1)
            ax1.legend().set_visible(False)
            ax1.set_title(f'Distribution {col_name}')

        sns.histplot(y=selected_column, hue=var_cible, data=sorted_df, ax=ax2, stat='density',legend=True)
        ax2.set_title(f'Distribution {col_name} by {var_cible}')
        plt.show()

# def afficher_graphique_pie(df, col_name):
#     fig, ax1 = plt.subplots(figsize=(6, 4))
#     df[col_name].value_counts().plot.pie(autopct='%1.1f%%', startangle=90, ax=ax1)
#     ax1.legend().set_visible(False)
#     ax1.set_title(f'Distribution {col_name}')
#     st.pyplot(fig)
        
def afficher_graphiques_pie_st(df, col_names):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))  # Ajustez la taille de la figure ici
    for i, col_name in enumerate(col_names):
        ax = (ax1, ax2)[i]
        df[col_name].value_counts().plot.pie(autopct='%1.1f%%', startangle=90, ax=ax, fontsize=10,pctdistance=0.75)
        ax.legend().set_visible(False)
        ax.set_title(f'Distribution {col_name}', fontweight='bold')
    st.pyplot(fig)


def afficher_graphiques_pie_st2(df, col_names):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4))  # Ajustez la taille de la figure ici
    for i, col_name in enumerate(col_names):
        ax = (ax1, ax2)[i]
        counts = df[col_name].value_counts()
        explode = [0.1 if label == 'unknown' else 0 for label in counts.index]
        counts.plot.pie(autopct='%1.1f%%', startangle=90, ax=ax, fontsize=10, pctdistance=0.75, explode=explode)
        ax.legend().set_visible(False)
        ax.set_title(f'Distribution {col_name}', fontweight='bold')
    st.pyplot(fig)     

def afficher_hist_st(df, col_names):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))  # Ajustez la taille de la figure ici
    for i, col_name in enumerate(col_names):
        ax = (ax1, ax2)[i]
        sns.histplot(y=col_name, data=df, ax=ax, bins=20)  # Utiliser sns.histplot pour l'histogramme
        ax.set_title(f'Distribution {col_name}', fontweight='bold')  # Mettre en gras le titre
    st.pyplot(fig)

def afficher_hist_smpl_st(df, col_init):
    fig, ax1 = plt.subplots(figsize=(6, 3))
    sns.histplot(y=df[col_init], ax=ax1)  # Utilisation de sns.histplot pour tracer l'histogramme
    ax1.set_title(f'Distribution {col_name}')
    st.pyplot(fig)

def hist_density(df, col_name, var_cible, ):
    order = sorted(df[col_name].unique())
    sorted_df = df.sort_values(by=col_name, key=lambda x: x.map({val: i for i, val in enumerate(order)}))
    fig, ax = plt.subplots(figsize=(6, 3))
    sns.histplot(data=sorted_df, y=col_name, hue=var_cible, stat='density', legend=True)
    ax.set_title(f'Distribution {col_name} by {var_cible}')
    plt.tight_layout()
    st.pyplot(fig)

def visual_hist_st(df, col_name, var_cible):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    order = sorted(df[col_name].unique())
    sorted_df = df.sort_values(by=col_name, key=lambda x: x.map({val: i for i, val in enumerate(order)}))

    sns.histplot(y=sorted_df[col_name], ax=ax1)
    ax1.set_title(f'Distribution {col_name}')
    
    sns.histplot(data=sorted_df, y=col_name, hue=var_cible, stat='density', legend=True, ax=ax2)
    ax2.set_title(f'Distribution {col_name} by {var_cible}')

    table_stat = test_stat(df, var_cible, 0.05)
    pvalue = table_stat.loc[col_name, 'p_value']

    ax2.text(0.8, 0.1, f'p-value = {pvalue}', horizontalalignment='right', verticalalignment='top', 
             transform=ax2.transAxes, fontsize=12, weight='bold', bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5'))

    plt.tight_layout()
    st.pyplot(fig)

def pct_count(x):
    return str(round((x.count() / len(x) * 100), 1)) + '%'

def calc_lim_iqr_inf(x):
    lim_iqr_inf = x.quantile(0.25) - 1.5 * (x.quantile(0.75) - x.quantile(0.25))
    if lim_iqr_inf < x.min():
        return x.min()
    else:
        return lim_iqr_inf

def calc_lim_iqr_sup(x):
    lim_iqr_max = x.quantile(0.75) + 1.5 * (x.quantile(0.75) - x.quantile(0.25))
    if lim_iqr_max > x.max():
        return x.max()
    else:
        return lim_iqr_max

def graph_analysis_num(df, selected_column, var_cible):
    """
    Effectue des analyses graphiques des variables numériques par rapport à une variable cible.

    :param df: DataFrame, le jeu de données.
    :param selected_column: str, le nom de la colonne sélectionnée.
    :param var_cible: str, le nom de la variable cible
    :return: dataframe et graphiques.
    """
    print('\n Analyses graphiques de variable numérique')

    df_num = df.select_dtypes(include=['int32','int64','float64'])
    result_dfs = []
    bins_ = 0
    for i, col_name in enumerate([selected_column]) :
        print(f"\n  {i+1}.a- Résumé des valeurs de la variable {col_name}")
        result = df.groupby([var_cible]).agg({col_name:[
            ("count", "count"),
            ("%", pct_count),
            ("min", "min"),
            ("lim_iqr_inf", calc_lim_iqr_inf),
            ("Q1", lambda x: x.quantile(0.25)),
            ("mean", "mean"),
            ("std", "std"),
            ("median", "median"),
            ("Q3", lambda x: x.quantile(0.75)),
            ("lim_iqr_sup", calc_lim_iqr_sup),
            ("max", "max")]})
        result.columns = ['Count', '%' ,'Min' ,'lim_iqr_inf', 'Q1','Mean', 'Ecart-type','Median', 'Q3', 'lim_iqr_sup',  'Max']

        # Calcul des statistiques descriptives pour la colonne sélectionnée
        desc_result = pd.DataFrame({
            'Count': df[col_name].count(),
            '%': '100%',
            'Min': df[col_name].min(),
            'lim_iqr_inf': calc_lim_iqr_inf(df[col_name]),
            'Q1': df[col_name].quantile(0.25),
            'Mean': df[col_name].mean(),
            'Ecart-type': df[col_name].std(),
            'Median': df[col_name].median(),
            'Q3': df[col_name].quantile(0.75),
            'lim_iqr_sup': calc_lim_iqr_sup(df[col_name]),
            'Max': df[col_name].max()
        }, index=[0])

        # Réorganiser les colonnes dans l'ordre de result
        desc_result = desc_result[result.columns]

        # Concaténer les résultats et afficher le tableau
        result_final = pd.concat([result, desc_result], axis=0)
        display(result_final)

        result_dfs.append(result_final)
        # Concaténation des DataFrames de chaque variable numérique
        result_df = pd.concat(result_dfs, axis=0)

        print(f"\n  {i+1}.b- Distribution de la variable {col_name}\n")

        bins_ = df[col_name].nunique() if df[col_name].nunique() <= 31 else 20
        fig, axes = plt.subplots(2, 3, figsize=(25, 12))
        # Sous-graphiques pour la première ligne
        ax1 = axes[0, 0]
        ax2 = axes[0, 1]
        ax3 = axes[0, 2]
        # Sous-graphiques pour la seconde ligne
        ax4 = axes[1, 0]
        ax5 = axes[1, 1]

        # Supprimer le dernier sous-graphique s'il n'est pas nécessaire
        plt.delaxes(axes[1, 2])
        sns.histplot(df[col_name], bins=bins_, ax=ax1)
        ax1.set_title(f'Distribution "{col_name}"')
        ax1.tick_params(axis='both', labelsize=16)
        ax1.title.set_fontsize(20)
        ax1.xaxis.label.set_fontsize(18)
        ax1.yaxis.label.set_fontsize(18)

        sns.kdeplot(df[col_name], fill=True, cut=0, ax=ax2)
        ax2.set_title(f'Courbe d\'estimation de la densité "{col_name}"')
        ax2.tick_params(axis='both', labelsize=16)
        ax2.title.set_fontsize(20)
        ax2.xaxis.label.set_fontsize(18)
        ax2.yaxis.label.set_fontsize(18)

        sns.histplot(df[col_name], bins=20, stat='density', cumulative=True, color='green', ax=ax3)
        ax3.set_title(f'Fonction de répartitions empiriques cumulées "{col_name}"')
        ax3.tick_params(axis='both', labelsize=16)
        ax3.title.set_fontsize(20)
        ax3.xaxis.label.set_fontsize(18)
        ax3.yaxis.label.set_fontsize(18)

        sns.boxplot(y = col_name, data = df,  ax=ax4)
        ax4.set_title(f'Boxplot "{col_name}"')
        ax4.tick_params(axis='both', labelsize=16)
        ax4.title.set_fontsize(20)
        ax4.xaxis.label.set_fontsize(18)
        ax4.yaxis.label.set_fontsize(18)

        sns.boxplot(x = var_cible, y = col_name, hue = var_cible, data = df, palette="Set2", legend=False, ax=ax5)
        ax5.set_title(f'Boxplot "{col_name}" vs "{var_cible}"')
        ax5.tick_params(axis='both', labelsize=16)
        ax5.title.set_fontsize(20)
        ax5.xaxis.label.set_fontsize(18)
        ax5.yaxis.label
        plt.show()

def determine_column_type(df, selected_column):
    """
    Détermine le type de la colonne sélectionnée.

    :param df: DataFrame, le jeu de données.
    :param selected_column: str, le nom de la colonne sélectionnée.
    :return: str, le type de la colonne ('catégorique' ou 'numérique').
    """
    if df[selected_column].dtype in ['object','category']:
        return 'catégorique'
    else:
        return 'numérique'

def interactive_graph_analysis(df, selected_column, var_cible):
    """
    Fonction interactive pour l'analyse graphique en fonction du type de colonne sélectionnée.

    :param df: DataFrame, le jeu de données.
    :param selected_column: str, le nom de la colonne sélectionnée.
    :param var_cible: str, le nom de la variable cible.
    """
    column_type = determine_column_type(df, selected_column)
    if column_type == 'catégorique':
        graph_analysis_cat(df, selected_column, var_cible)
    elif column_type == 'numérique':
        graph_analysis_num(df, selected_column, var_cible)

def create_stats_colonne(data, column_name):
    min_value = data[column_name].min().astype(int)
    q1_value = data[column_name].quantile(0.25).astype(int)
    median_value = data[column_name].median().astype(int)
    mean_value = data[column_name].mean().astype(int)
    q3_value = data[column_name].quantile(0.75).astype(int)
    max_value = data[column_name].max().astype(int)
    iqr_ = q3_value - q1_value
    limite_iqr = int(q3_value + 1.5 * iqr_)

    return min_value, q1_value, median_value, mean_value, q3_value, max_value, iqr_, limite_iqr

# month_dict = {
#         'jan': 1,
#         'feb': 2,
#         'mar': 3,
#         'apr': 4,
#         'may': 5,
#         'jun': 6,
#         'jul': 7,
#         'aug': 8,
#         'sep': 9,
#         'oct': 10,
#         'nov': 11,
#         'dec': 12
#     }

def graph_cible(var_cible, df):
    fig = plt.figure(figsize=(5,2))
    ax = sns.countplot(x=var_cible, data=df, hue=var_cible)
    total = float(len(df[var_cible]))
    for p in ax.patches:
        height = p.get_height()
        ax.text(p.get_x() + p.get_width() / 2.,
                height / 2,
                f'{height / total * 100:.2f}%',
                ha="center", va="center", fontsize=10, weight='bold', color='white')
    ax.set_ylabel('Effectif')
    plt.title(f'Répartition de la variable cible "{var_cible}"\n')
    st.pyplot(fig)