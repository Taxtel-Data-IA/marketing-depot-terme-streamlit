import numpy as np
import pandas as pd
import base64
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency as ch_ctg
import matplotlib.pyplot as plt
plt.rc('font', size=8)
import seaborn as sns
sns.set_theme()
import plotly.express as px
import plotly.graph_objects as go
import ipywidgets as widgets
from IPython.display import display
import streamlit as st
st.set_page_config(layout="wide")
from PIL import Image, ImageDraw, ImageOps
import io
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import LabelEncoder
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import warnings
from sklearn.exceptions import InconsistentVersionWarning

# Filtrer le warning spécifique
warnings.filterwarnings("ignore", category=InconsistentVersionWarning, message=".*Trying to unpickle estimator*")

# Charger le contenu du fichier CSS
def load_css(file_path):
    with open(file_path, "r") as f:
        return f.read()
    
# Charger le fichier CSS personnalisé
def load_police_glob(file_path):
    with open(file_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Fonction pour appliquer la bordure orange
def highlight_row(x, row_value):
    color = 'border: 4px solid orange;'
    df1 = pd.DataFrame('', index=x.index, columns=x.columns)
    df1.loc[x['Model'] == row_value, :] = color
    return df1

def highlight_rows(x, row_value1, row_value2, row_value3):
    train_color = 'color: #67c8f7; font-weight: bold;'
    test_color = 'color: #fb2e01; font-weight: bold;'
    diff_color = 'color: LawnGreen; font-weight: bold;'
    df1 = pd.DataFrame('', index=x.index, columns=x.columns)
    
    df1.loc[x['Model'] == row_value1, :] = train_color
    df1.loc[x['Model'] == row_value2, :] = test_color
    df1.loc[x['Model'] == row_value3, :] = diff_color
    
    return df1

# Fonction pour colorer la ligne sélectionnée
# def color_row(row, row_to_color):
#     color = 'background-color: yellow' if row.name == row_to_color else ''
#     return [color] * len(row)
# def colorize(val, row_to_gradient, colors):
#     if val.name == row_to_gradient:
#         return [f'background-color: rgba({int(255*c[0])},{int(255*c[1])},{int(255*c[2])},0.6)' for c in colors]

       
st.markdown(
    """
    <style>
    body {
        font: 12px 'Arial', sans-serif;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Fonction pour convertir une image en base64
def get_image_base64(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")

# Appliquer le masque de coins arrondis à l'image
def rounded_corners(image, radius):
    """mettre un bord arrondi à une image

    Args:
        image (img): l'image à arrodi
        radius (int): valeur de l'arrondissement

    Returns:
        image: img
    """
    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle([(0, 0), image.size], fill=255, radius=radius)
    result = ImageOps.fit(image, mask.size)
    result.putalpha(mask)
    return result


# Déclaration types de variables
NUMERIC_DTYPES = ['int32', 'int64', 'float64']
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

def sampling(df, nb):
     """
     Effectue un échantillonnage aléatoire du DataFrame.

     :param df: DataFrame, le jeu de données initial.
     :param nb: int, le nombre d'échantillons à sélectionner.
     :return: DataFrame, un échantillon aléatoire du DataFrame initial.
     """
     df_samp = df.sample(nb)
     df_samp = df_samp.astype(str)
     return df_samp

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
    result = pd.DataFrame(result).T
    result.columns = result.iloc[0]
    result = result.drop(result.index[0])
    result = result.astype(str)
    return result

def summarizing(df):
    """
    Résume les informations essentielles sur chaque variable du jeu de données.

    :param df: DataFrame, le jeu de données à analyser.
    :return: DataFrame, un résumé des variables.
    """
    table = pd.DataFrame(
        index=df.columns,
        columns=['type_info', 'nb_unique_values', 'list_unique_values', '%_NA',"mean_or_mode", "remarques"])
    table['type_info'] = df.dtypes.values
    table['%_NA'] = df.isna().sum().values / len(df)
    table['nb_unique_values'] = df.nunique().values

    get_list_unique_values = lambda col: np.sort(col.unique()) if col.nunique() < 6 else "Too many categories..." if col.dtypes in ["O",'Categorical'] else "Too many values..."

    get_mean_mode = lambda col: col.mode()[0] if col.dtypes in ['object','category','string'] else round(col.mean(), 2)

    def alerts(colonne, thresh_na=0.25, thresh_balance=0.8):
        if (colonne.isna().sum() / len(df)) > thresh_na:
            return "Too many missing values ! "
        elif colonne.value_counts(normalize=True).values[0] > thresh_balance:
            return "It's imbalanced !"
        else:
            return ""

    table['list_unique_values'] = df.apply(get_list_unique_values)
    table['mean_or_mode'] = df.apply(get_mean_mode)
    table['remarques'] = df.apply(alerts)
    table = table.astype(str)
    return table

def test_stat2(df,var_cible,alpha):
    """
    Effectue des tests statistiques sur toutes les variables par rapport à une variable cible.

    :param df: DataFrame, le jeu de données.
    :param var_cible: str, le nom de la variable cible.
    :param alpha: float, le niveau de signification.
    :return: DataFrame, un tableau contenant les résultats des tests statistiques.
    """
    df_other = df.drop(var_cible, axis=1)

    test_stat = pd.DataFrame(index=df_other.columns, columns=['test_stat_type', 'p_value_test', f'Liaison_avec_{var_cible} : (alpha = {alpha})'])
    
    for col in df_other.columns:
        dt = None
        type_test = None
        p_value = None
        conclusion = None

        if df_other[col].dtype in NUMERIC_DTYPES:
            dt = df_other[col].dtype
            type_test = 'anova'
            formula = f'{col} ~ {var_cible}'
            result = smf.ols(formula, data=df).fit()
            test = sm.stats.anova_lm(result)
            p_value = test.loc[var_cible, 'PR(>F)']
            conclusion = "yes" if p_value < alpha else "no"

        # elif pd.api.types.is_categorical_dtype(df_other[col]):
            # dt = CategoricalDtype()
        elif  df_other[col].dtype in CATEGORICAL_DTYPE :
            dt = df_other[col].dtype
            type_test = 'chi2'
            ct = pd.crosstab(df[col], df[var_cible])
            test = ch_ctg(ct)
            p_value = test[1]
            conclusion = "yes" if p_value < alpha else "no"

        # table.loc[col, 'dt'] = dt
        test_stat.loc[col, 'test_stat_type'] = type_test
        test_stat.loc[col, 'p_value_test'] = '{:0.2e}'.format(p_value)
        test_stat.loc[col, f'Liaison_avec_{var_cible} : (alpha = {alpha})'] = conclusion

        test_stat = test_stat.astype(str)

    return test_stat

def summarizing2(df,var_cible ,alpha):
    """
    Résume les informations essentielles sur chaque variable du jeu de données.

    :param df: DataFrame, le jeu de données à analyser.
    :return: DataFrame, un résumé des variables.
    """
    table = pd.DataFrame(
        index=df.columns,
        columns=['type_info', 'nb_unique_values', 'list_unique_values', '%_NA',"mean_or_mode", "remarques"])
    table['type_info'] = df.dtypes.values
    table['%_NA'] = df.isna().sum().values / len(df)
    table['nb_unique_values'] = df.nunique().values

    get_list_unique_values = lambda col: np.sort(col.unique()) if col.nunique() < 6 else "Too many categories..." if col.dtypes in ["O",'Categorical'] else "Too many values..."

    get_mean_mode = lambda col: col.mode()[0] if col.dtypes in ['object','category','string'] else round(col.mean(), 2)

    def alerts(colonne, thresh_na=0.25, thresh_balance=0.8):
        if (colonne.isna().sum() / len(df)) > thresh_na:
            return "Too many missing values ! "
        elif colonne.value_counts(normalize=True).values[0] > thresh_balance:
            return "It's imbalanced !"
        else:
            return ""
    

    table['list_unique_values'] = df.apply(get_list_unique_values)
    table['mean_or_mode'] = df.apply(get_mean_mode)
    table['remarques'] = df.apply(alerts)

    test_stat_results = test_stat2(df, var_cible, alpha)

    table = table.join(test_stat_results,how='left')
    table = table.astype(str)
    return table

def infos_num_var_st(df):
    """
    Affiche un résumé des variables numériques du jeu de données.

    :param df: DataFrame, le jeu de données à analyser.
    """
    st.markdown("\n **Description**")
    descr = df.describe().astype(int)
    descr = descr.astype(str)
    st.table(descr)
    st.markdown("\n **Corrélation (%)**\n")
    fig, ax = plt.subplots(figsize = (7 ,2))
    heatmap = sns.heatmap((df.select_dtypes(include=NUMERIC_DTYPES).corr()) * 100, 
                      fmt='.1f', 
                      annot=True, 
                      ax=ax, 
                      cmap="Reds",
                      annot_kws={"fontsize": 7},  # Ajustez la taille de la police des annotations
                      xticklabels=True, yticklabels=True)  # Affichage des étiquettes sur les axes x et y

    # Réduction de la taille de la police des étiquettes sur les axes x et y
    heatmap.set_xticklabels(heatmap.get_xticklabels(), fontsize=7)  # Ajustez la taille de la police des étiquettes sur l'axe x
    heatmap.set_yticklabels(heatmap.get_yticklabels(), fontsize=7)  # Ajustez la taille de la police des étiquettes sur l'axe y
    st.pyplot(fig)

def infos_cat_var_st(df):
    """
    Affiche un résumé des variables catégorielles du jeu de données.

    :param df: DataFrame, le jeu de données à analyser.
    :return: DataFrame, un résumé des statistiques descriptives pour les variables catégorielles.
    """
    descr = df.describe(exclude=np.number)
    descr = descr.astype(str)
    st.table(descr)

def plot_variable_cible(df, var_cible):
    """Cette fonction crée un graphique de distribution de la variable cible

    Args:
        df (dataframe): le jeu de données
        var_cible (var): la variable cible
    """
    fig = plt.figure(figsize=(7, 2))
    ax = sns.countplot(x=var_cible, data=df, hue=var_cible)
    total = float(len(df[var_cible]))
    for p in ax.patches:
        height = p.get_height()
        ax.text(p.get_x() + p.get_width() / 2.,
                height / 2,
                f'{height / total * 100:.2f}%',
                ha="center", va="center", fontsize=10, weight='bold', color='white')
    ax.set_ylabel('Effectif')
    plt.title(f'Répartition de la variable cible "{var_cible}"')
    st.pyplot(fig)

def plot_variable_cible_px(df, var_cible):
    """Cette fonction crée un graphique de distribution de la variable cible avec Plotly.

    Args:
        df (dataframe): le jeu de données
        var_cible (var): la variable cible
    """
    # Définir la carte de couleurs
    color_map = {'yes': '#67c8f7', 'no': '#fb2e01'}
    
    # Calculer les effectifs et les pourcentages
    count_df = df[var_cible].value_counts().reset_index()
    count_df.columns = [var_cible, 'count']
    count_df['percentage'] = count_df['count'] / count_df['count'].sum() * 100
    count_df = count_df.sort_values(var_cible, ascending=False)

    # Créer un graphique de distribution
    fig = px.bar(
        count_df, 
        x=var_cible, 
        y='count', 
        color=var_cible, 
        text='percentage',
        color_discrete_map=color_map
    )

    # Personnaliser les annotations
    fig.update_traces(
        texttemplate='%{text:.2f}%', 
        textposition='inside',
        insidetextanchor='middle',  # Ajouté pour centrer le texte 
        textfont=dict(size=20, color='white', family='Arial')
    )

    # Mettre à jour les axes et le titre
    fig.update_layout(
        xaxis=dict(
            title=var_cible,
            titlefont=dict(size=14),
            tickfont=dict(size=16)
        ),
        yaxis_title='Effectif',
        title=f'Répartition de la variable cible "{var_cible}"',
        title_x=0.3,
        showlegend=False
    )

    # Afficher le graphique avec Streamlit
    st.plotly_chart(fig)

def afficher_graphiques_pie_st(df, col_names):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4))  # Ajustez la taille de la figure ici
    for i, col_name in enumerate(col_names):
        ax = (ax1, ax2)[i]
        df[col_name].value_counts().plot.pie(autopct='%1.1f%%', startangle=90, ax=ax, fontsize=10,pctdistance=0.75)
        ax.legend().set_visible(False)
        ax.set_title(f'Distribution {col_name}', fontweight='bold')
    st.pyplot(fig)

# def afficher_graphiques_donut_st(df, col_names):
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 4))  # Ajustez la taille de la figure ici
#     for i, col_name in enumerate(col_names):
#         ax = (ax1, ax2)[i]
#         counts = df[col_name].value_counts()
#         explode = [0.1 if label == 'unknown' else 0 for label in counts.index]
#         ax.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=90, pctdistance=0.75, explode=explode)
#         ax.set_title(f'Distribution {col_name}', fontweight='bold')
#         centre_circle = plt.Circle((0,0), 0.4, color='white', fc='white', linewidth=1.25)
#         ax.add_artist(centre_circle)
#     st.pyplot(fig)

def afficher_graphiques_donut_st_unknown(df, col_names):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 2))  # Ajustez la taille de la figure ici
    for i, col_name in enumerate(col_names):
        ax = (ax1, ax2)[i]
        counts = df[col_name].value_counts()
        labels = counts.index
        
        # Définir les couleurs en mettant 'unknown' en rouge
        colors = ['red' if label in ['unknown', 'other'] else None for label in labels]
        
        explode = [0.1 if label in ['unknown', 'other'] else 0 for label in labels]
        
        # Tracer le pie chart avec les couleurs spécifiées
        wedges, texts, autotexts = ax.pie(counts, labels=labels, autopct='%1.1f%%', startangle=90, 
                                          pctdistance=0.75, explode=explode, colors=colors)
        
        for autotext in autotexts:
            autotext.set_color('black')
            autotext.set_fontsize(5)
        
        for text in texts:
            text.set_fontsize(5)  # Réduire la taille de la police des légendes
        
        ax.set_title(f'Distribution {col_name}', fontweight='bold', fontsize=7)
        centre_circle = plt.Circle((0,0), 0.3 , color='white', fc='white', linewidth=1)
        ax.add_artist(centre_circle)
    st.pyplot(fig)

def afficher_graphiques_donut_st_unknown_px(df, col_names):
    """fait un graphique en pie en mettant en évidence les unknown et other

    Args:
        df (dataframe): les données
        col_names (str): la colonne avec les valeurs
    """
    
    fig = make_subplots(rows=1, cols=len(col_names), subplot_titles=[f"Distribution {col_name}" for col_name in col_names], 
                        specs=[[{'type':'domain'}]*len(col_names)], 
                        horizontal_spacing=0.2)  # Ajuster l'espacement horizontal ici
    
    for i, col_name in enumerate(col_names):
        counts = df[col_name].value_counts()
        labels = counts.index
        
        # Définir les couleurs en mettant 'unknown' en rouge
        colors = ['red' if label in ['unknown', 'other'] else '67c8f7' for label in labels]

        # Définir l'éclatement des sections pour 'unknown' et 'other'
        explode = [0.1 if label in ['unknown', 'other'] else 0 for label in labels]
        
        # Créer le dataframe pour Plotly
        data = pd.DataFrame({'labels': labels, 'values': counts.values})
        data['colors'] = colors
        
        # Tracer le donut chart avec les couleurs spécifiées
        fig.add_trace(go.Pie(values=data['values'], labels=data['labels'], textinfo='percent+label',
                             insidetextfont=dict(color='white', size=13),
                             hole=0.4,
                             pull=explode,  # Spécifier l'éclatement des sections
                             marker=dict(colors=colors)),
                      row=1, col=i+1)
        # Ajuster l'angle de départ des segments
        fig.update_traces(rotation=90, row=1, col=i+1)
        
        # Ajuster la mise en forme du texte extérieur (labels)
        fig.update_traces(textposition='outside', textfont_size=12, row=1, col=i+1)
    
    # Ajuster la hauteur de la figure
    fig.update_layout(height=500, showlegend=False)
    
    # Ajuster le titre du graphique vers le haut
    for annot in fig.layout.annotations:
        annot.update(y=1.2,  # Ajuster la position y du titre
                     yanchor='bottom')  # Ancrer le titre par le bas
    
    # Afficher la figure avec Streamlit
    st.plotly_chart(fig)

# def afficher_hist_st(df, col_names):
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))  # Ajustez la taille de la figure ici
#     for i, col_name in enumerate(col_names):
#         ax = (ax1, ax2)[i]
#         sns.histplot(y=col_name, data=df, ax=ax, bins=20)  # Utiliser sns.histplot pour l'histogramme
#         ax.set_title(f'Distribution {col_name}', fontweight='bold')  # Mettre en gras le titre
#     st.pyplot(fig)

def afficher_hist_st_unknown(df, col_names):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))  # Ajustez la taille de la figure ici
    for i, col_name in enumerate(col_names):
        ax = (ax1, ax2)[i]
        data = df[col_name]
        
        # Tracer l'histogramme pour les autres modalités avec la couleur par défaut
        sns.histplot(y=data[~data.isin(['unknown', 'other'])], ax=ax, bins=20, label='other')
        
        # Tracer l'histogramme pour la modalité "unknown" en orange
        sns.histplot(y=data[data.isin(['unknown', 'other'])], color='red', ax=ax, bins=20, label='unknown')
        
        ax.set_title(f'Distribution {col_name}', fontweight='bold')  # Mettre en gras le titre
    st.pyplot(fig)

from plotly.subplots import make_subplots
def afficher_hist_st_unknown_px(df, col_names):
    # Créer les subplots
    fig = make_subplots(rows=1, cols=2, subplot_titles=[f'Distribution {col}' for col in col_names])

    for i, col_name in enumerate(col_names):
        df = df.sort_values(col_names, ascending=False)
        data = df[col_name]

        # Histogramme pour la modalité "unknown"
        fig.add_trace(
            go.Histogram(
                y=data[data.isin(['unknown', 'other'])],
                nbinsy=20,
                name='unknown',
                marker=dict(color='red'),
                showlegend=False
            ),
            row=1, col=i+1
        )
        
        # Histogramme pour les autres modalités
        fig.add_trace(
            go.Histogram(
                y=data[~data.isin(['unknown', 'other'])],
                nbinsy=20,
                name='other',
                marker=dict(color='#67c8f7'),
                showlegend=False
            ),
            row=1, col=i+1
        )
        fig.update_xaxes(title_text=col_name, row=1, col=i+1)
        fig.update_yaxes(title_text='Count', row=1, col=i+1)

    fig.update_layout(height=500, width=1500)
    st.plotly_chart(fig)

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

from pandas.api.types import CategoricalDtype
def test_stat(df, var_cible ,alpha):
    """
    Effectue des tests statistiques sur toutes les variables par rapport à une variable cible.

    :param df: DataFrame, le jeu de données.
    :param var_cible: str, le nom de la variable cible.
    :param alpha: float, le niveau de signification.
    :return: DataFrame, un tableau contenant les résultats des tests statistiques.
    """
    df_other = df.drop(var_cible, axis=1)

    table = pd.DataFrame(index=df_other.columns, columns=['type_var', 'type_test', 'alpha','p_value', f'Liaison_avec_{var_cible}'])
    
    for col in df_other.columns:
        dt = None
        type_var = None
        type_test = None
        p_value = None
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

        # elif pd.api.types.is_categorical_dtype(df_other[col]):
            # dt = CategoricalDtype()
        elif  df_other[col].dtype in CATEGORICAL_DTYPE :
            dt = df_other[col].dtype
            type_var = 'cat'
            type_test = 'chi2'
            ct = pd.crosstab(df[col], df[var_cible])
            test = ch_ctg(ct)
            p_value = test[1]
            conclusion = "yes" if p_value < alpha else "no"

        # table.loc[col, 'dt'] = dt
        table.loc[col, 'type_var'] = type_var
        table.loc[col, 'type_test'] = type_test
        table.loc[col, 'alpha'] = alpha
        # table.loc[col, 'p_value'] = '{:.10f}'.format(p_value)
        table.loc[col, 'p_value'] = '{:0.2e}'.format(p_value)
        # table.loc[col, 'p_value'] = p_value
        table.loc[col, f'Liaison_avec_{var_cible}'] = conclusion

        table = table.astype(str)
        
    return table

def visual_hist_st(df, col_name, var_cible):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4))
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

def visual_hist_st_px(df, col_name, var_cible):
    # Tri des données
    order = sorted(df[col_name].unique())
    sorted_df = df.sort_values(by=col_name, ascending=False)
    # , key=lambda x: x.map({val: i for i, val in enumerate(order)}))

    # Création de l'histogramme pour le premier graphique
    hist1 = px.histogram(sorted_df, y=col_name,  color_discrete_sequence=['#4BB4E6'])
    hist1.update_layout(title=f'Distribution {col_name}')

    # Création de l'histogramme pour le deuxième graphique avec le paramètre var_cible
    color_map = {'yes': '#67c8f7', 'no': '#fb2e01'}
    hist2 = px.histogram(sorted_df, y=col_name, color=var_cible, histnorm='probability', color_discrete_map=color_map, opacity=0.8)
    hist2.update_xaxes(categoryorder='category descending')
    hist2.update_layout(title=f'Distribution {col_name} by {var_cible}', barmode='overlay', bargap=0.5)

    
    # Calcul et ajout du p-value dans le deuxième graphique
    table_stat = test_stat(df, var_cible, 0.05)
    pvalue = table_stat.loc[col_name, 'p_value']
    pvalue = float(pvalue)
    text_pvalue = f'{pvalue} (<0.05)' if pvalue<0.05 else f'{pvalue} (>0.05)'
    hist2.add_annotation(
        text=f'<b>p-value = {text_pvalue}</b>',  # Mettre la p-value en gras
        xref="paper", yref="paper",
        x=.95, y=1.05,
        showarrow=False,
        font=dict(size=12, color="black"),
        bgcolor="yellow",
        bordercolor="black",
        borderwidth=1,
        borderpad=4,
        opacity=0.9
    )

    col1, col2 = st.columns(2)
    col1.plotly_chart(hist1)
    col2.plotly_chart(hist2)

def visual_bar_st(df, col_name, var_cible):
    # Tri des données
    order = sorted(df[col_name].unique())
    sorted_df = df.sort_values(by=col_name, ascending=False)
    df_bar = df.groupby([var_cible, col_name]).size().reset_index(name='count')

    color_map = {'yes': '#67c8f7', 'no': '#fb2e01'}
    hist = px.bar(df_bar, x=col_name, y="count",color=var_cible,  color_discrete_map=color_map, opacity=0.8)
    hist.update_layout(title=f'Distribution {col_name} by {var_cible}', barmode='overlay', bargap=0.5)
    
    return st.plotly_chart(hist)

def visual_bar_st2(df, col_name, var_cible):
    # Tri des données uniques dans col_name
    order = sorted(df[col_name].unique())  # Tri des valeurs uniques dans col_name
    sorted_df = df.sort_values(by=col_name, ascending=True)  # Tri du DataFrame complet par col_name

    # Création d'un DataFrame groupé par var_cible et col_name, avec comptage du nombre d'occurrences
    df_bar = df.groupby([var_cible, col_name]).size().reset_index(name='count')

    # Calcul des pourcentages par valeurs de var_cible (yes/no) pour chaque col_name
    df_bar['percent'] = df_bar.apply(lambda row: row['count'] / df_bar[df_bar[col_name] == row[col_name]]['count'].sum() * 100, axis=1)

    # Définition de la carte de couleurs pour var_cible
    color_map = {'yes': '#67c8f7', 'no': '#fb2e01'}
    
    # Création du graphique à barres avec Plotly Express
    # hist = px.histogram(df_bar, x=col_name, y="count", color=var_cible, color_discrete_map=color_map)
    hist = px.histogram(sorted_df, x=col_name,  color=var_cible, histnorm='probability', color_discrete_map=color_map, opacity=0.8)

    # Mise à jour de la mise en page du graphique
    hist.update_layout(title=f'Distribution {col_name} by {var_cible}', bargap=0.5)

    # Calcul et ajout du p-value dans le deuxième graphique
    table_stat = test_stat(df, var_cible, 0.05)
    pvalue = table_stat.loc[col_name, 'p_value']
    pvalue = float(pvalue)
    text_pvalue = f'{pvalue} (<0.05)' if pvalue<0.05 else f'{pvalue} (>0.05)'
    hist.add_annotation(
        text=f'<b>p-value = {text_pvalue}</b>',  # Mettre la p-value en gras
        xref="paper", yref="paper",
        x=0.7, y=1,
        showarrow=False,
        font=dict(size=12, color="black"),
        bgcolor="yellow",
        bordercolor="black",
        borderwidth=1,
        borderpad=4,
        opacity=0.9
    )

    return st.plotly_chart(hist)

# fonction pour filtrer et reshaper data via ces colonnes
def filter_col_reshape(df, columns):
    """filter et reshaper df via columns

    Args:
        df (dataframe): la dataframe à traiter
        columns (list): liste des colonnes de reshape

    Returns:
        df: un dataframe filtré et reshaper
    """
    # Sélectionner les lignes avec les colonnes spécifiées
    df = df.loc[df['Model'].isin(columns), ].copy()
    
    # Convertir les pourcentages en float et arrondir à 2 décimales
    df.loc[:, df.columns != "Model"] = df.loc[:, df.columns != "Model"].map(lambda x: float(x.strip('%')) if isinstance(x, str) else x).round(2)
    
    # Transposer et réinitialiser l'index
    df = df.T.reset_index()
    
    # Renommer les colonnes en fonction de la première ligne et supprimer cette ligne
    df.columns = df.iloc[0]
    df = df.iloc[1:]
    
    # Faire fondre le dataframe pour obtenir les colonnes 'Model', 'Kpi' et 'Score'
    df = pd.melt(df, id_vars=['Model'], var_name='Kpi', value_name='Score (%)')
    
    # Trier les valeurs par 'Kpi' de manière décroissante
    df = df.sort_values(by='Kpi', ascending=False)
    
    return df

def compare_train_test(df, title, training_kpi, test_kpi, yshift_train=15, yshift_test=-100):
                x_col = "Model"
                y_col = "Score (%)"
                color_col = "Kpi"
                color_map = {training_kpi: "#67c8f7", test_kpi: "#fb2e01"}
                
                fig = px.bar(df, x=x_col, y=y_col, color=color_col, barmode="overlay", title=title,
                            color_discrete_map=color_map, opacity=1, labels={"Kpi": ""})
                
                # Ajouter des annotations manuellement
                for i, row in df.iterrows():
                    if row[color_col] == training_kpi:
                        fig.add_annotation(
                            x=row[x_col],
                            y=row[y_col],
                            text=f"{row[y_col]:.2f}",
                            showarrow=False,
                            yshift=yshift_train  # Ajustez ce décalage pour positionner les labels en haut
                        )
                            
                        diff =  row["Score (%)"]  - df[df["Model"] == row["Model"]]["Score (%)"].values[1] 
                        fig.add_annotation(
                            x=row["Model"],
                            y=row["Score (%)"],
                            xshift= 25,
                            text=f"Overfitting: {diff:.2f}",
                            font_color="LawnGreen",
                            showarrow=True,
                            arrowhead=1,
                            arrowcolor="LawnGreen",
                            arrowwidth=2,
                            ax=0,
                            ay=-50
                        )
                    elif row[color_col] == test_kpi:
                        fig.add_annotation(
                            x=row[x_col],
                            y=row[y_col],
                            text=f"{row[y_col]:.2f}",
                            showarrow=False,
                            yshift=yshift_test  # Ajustez ce décalage pour positionner les labels au centre
                        )
                # Fixer l'axe y à une valeur de 100
                fig.update_yaxes(range=[0, 100])
                        
                
                # Affichage du graphique à barres avec Streamlit
                st.plotly_chart(fig)

