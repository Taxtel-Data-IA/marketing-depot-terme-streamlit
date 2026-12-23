from Sources.functions.functions_streamlit import *
from PIL import Image
from io import BytesIO



def main():

    st.markdown(
        """
        <style>
        body {
            font: 'Montserrat', sans-serif;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    css_tab_file_path = "Sources/Style/style_st_tab.css"
       
    # Titre du projet
    st.markdown('### <span style="color:#FF7900">PREDICTION DU SUCCES D’UNE CAMPAGNE MARKETING POUR UNE OFFRE BANCAIRE</span>', unsafe_allow_html=True)
    # st.markdown('## <span style="color:#CCCCCC">CAMPAGNE MARKETING </span>', unsafe_allow_html=True)

    ############################# SIDEBAR ############################################################################################################
    
    html_title_side = """
    <div style="background-color:#5B9BD5;padding:3px;border-radius:10px;">
    <h3 style="color:white;text-align:center;">ORANGE DATA ANALYST Promo 3 (Oct-23)</h3>
    </div>
    """
    st.sidebar.markdown(html_title_side, unsafe_allow_html=True)

    st.sidebar.markdown("\n", unsafe_allow_html=True)

    html_subtitle_side = """
    <div style="background-color:#FF7900;padding:3px;border-radius:10px;">
    <h3 style="color:white;text-align:center;">MISE EN PLACE D’UN MODELE DE MACHINE LEARNING (CAMPAGNE MARKETING)
    </h3>
    </div>
    """
    st.sidebar.markdown(html_subtitle_side, unsafe_allow_html=True)

    st.sidebar.title("Sommaire")
    pages=["Introduction & Dataset", "Data Quality & Exploratory Analysis", "Preprocessing & Modelization", "Interpretation & Perspectives"]
    page=st.sidebar.radio("Aller vers", pages)

    st.sidebar.markdown("\n", unsafe_allow_html=True)

    def drapeau(pays):
        data = get_image_base64(f"ressources/img/Flag/Flag_of_{pays}.png")
        return f'<img src="data:image/png;base64,{data}" style="width:25px; vertical-align:middle; margin-right:4px;">'

    drapeaux_collegues = "".join(drapeau(p) for p in ["Morocco", "Cameroon", "Guinea Conakry"])

    structure_html = f"""
    <div style="background-color:#565656; padding:10px; border-radius:10px; color:white;">
    <h3 style="color:white;">Team Projet :</h3>
    <ul style="padding-left:20px; margin:0;">
    <li style="color:white;">4 collègues multi-cultures : {drapeaux_collegues}</li>
    <li style="color:white;"><a href="https://www.linkedin.com/in/tantely-rivoniaina-rabemananjara/" target="_blank" style="text-decoration:none; color:white;">{drapeau("Madagascar")} Rivoniaina Tantely RABEMANANJARA</a></li>
    </ul>
    </div>
    """
    st.sidebar.markdown(structure_html, unsafe_allow_html=True)

    # Image
    st.sidebar.markdown("\n", unsafe_allow_html=True)
    chemin_image = "./ressources/img/title_img.png"
    # Charger l'image
    image = Image.open(chemin_image)
    
    image_rounded = rounded_corners(image, 25) 

    # Afficher l'image avec des coins arrondis dans la barre latérale ()
    st.logo(image_rounded)
    # st.sidebar.image(image_rounded, use_column_width=True)
    # st.sidebar.markdown("\n", unsafe_allow_html=True)

    ############################# IMPORT DATA ############################################################################################################

    df = pd.read_csv("Sources/fichier/Data Input/bank.csv")
    df_viz = pd.read_csv('./Sources/fichier/Data Input/bank_transformed.csv', sep=";")
    df_mod = pd.read_csv('./Sources/fichier/Data Input/bank_cleaned.csv', sep=";")
    X_test = pd.read_csv('./Sources/fichier/Data Input/X_test.csv', sep=";")
    X_test_preprocessed = pd.read_csv('./Sources/fichier/Data Input/X_test_preprocessed.csv', sep=",")
    
    # df_rf = pd.read_csv('./Sources/fichier/Model Result/RF Best Estimator.csv', sep=";")
    # df_svm = pd.read_csv('./Sources/fichier/Model Result/SVM Best Estimator.csv', sep=";")
    # df_svm_predict_proba = pd.read_csv('./Sources/fichier/Model Result/SVM Predict Proba.csv', sep=";")
    # df_gbc = pd.read_csv('./Sources/fichier/Model Result/GBC Best Estimator.csv', sep=";")
    df_rf_sans_dur = pd.read_csv('./Sources/fichier/Model Result/RF Best Estimator 2.csv', sep=";")
    synthese_model = pd.read_csv('./Sources/fichier/Model Result/Synthese_Model.csv', sep=";")

    @st.cache_resource
    def load_rf_model():
        return joblib.load('./Sources/fichier/Model/RF_best_estimator.joblib')

    @st.cache_resource
    def load_svm_model():
        return joblib.load('./Sources/fichier/Model/SVM_best_estimator.joblib')

    @st.cache_resource
    def load_svm_predict_proba_model():
        return joblib.load('./Sources/fichier/Model/SVM_Predict_Proba.joblib')

    @st.cache_resource
    def load_gbc_model():
        return joblib.load('./Sources/fichier/Model/GBC_best_estimator.joblib')

    # Load models with caching
    model_rf = load_rf_model()
    model_svm = load_svm_model()
    model_svm_predict_proba = load_svm_predict_proba_model()
    model_gbc = load_gbc_model()
    
    # model_rf = joblib.load('./Sources/fichier/Model/RF_best_estimator.joblib')
    # model_svm = joblib.load('./Sources/fichier/Model/SVM_best_estimator.joblib')
    # model_svm_predict_proba = joblib.load('./Sources/fichier/Model/SVM_Predict_Proba.joblib')
    # model_gbc = joblib.load('./Sources/fichier/Model/GBC_best_estimator.joblib')
    model_rf_sans_dur = joblib.load('./Sources/fichier/Model/RF_best_estimator_2.joblib')
    
    # Load the data
    # Filtrer les warnings spécifiques de scikit-learn
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning, message=".*Trying to unpickle estimator.*")
    X_train_np = pd.read_csv("./Sources/fichier/base_separated/X_train.csv", sep=";").values
    X_test_np = pd.read_csv("./Sources/fichier/base_separated/X_test.csv", sep=",").values
    y_train_np = pd.read_csv("./Sources/fichier/base_separated/y_train.csv", sep=";").iloc[:, 0]
    y_test_np = pd.read_csv("./Sources/fichier/base_separated/y_test.csv", sep=";").iloc[:, 0]
    
    ############################# CORPS ############################################################################################################

    if page == pages[0] :
        
        tab_0 = ["**INTRODUCTION**", "**DATASET**"]
        css_tab_file_path = "Sources/Style/style_st_tab.css"

        # Vérifier si le fichier existe et le charger
        css_tab_content = load_css(css_tab_file_path)
        st.markdown(f"<style>{css_tab_content}</style>", unsafe_allow_html=True)

        tabs0 = st.tabs(tab_0)

        with tabs0[0]: 
            st.markdown('## <span style="color:#FF7900">I- Introduction au projet</span>', unsafe_allow_html=True)

            st.markdown('###  <span style="color:#527EDB">A- Contexte</span>', unsafe_allow_html=True)
            texte = """
            Dans le monde des affaires, l’<span style="color:orange">**efficience**</span> est un enjeu majeur. 
            Les entreprises cherchent à être efficaces tout en <span style="color:orange">**minimisant les coûts**</span> associés à leurs actions.
            L’un de ces coûts est celui associé aux campagnes marketing.
            """
            st.markdown(texte, unsafe_allow_html=True)

            texte = """
            A ce sujet, l’efficacité se vérifie par la définition la plus fiable possible du 
            <span style="color:orange">**profil type à cibler**</span> dans les campagnes marketing
            et dans notre cas de figure, de la cible la plus encline à souscrire à un produit commercialisé.
            """
            st.markdown(texte, unsafe_allow_html=True)

            texte = """
            Une <span style="color:orange">**campagne marketing efficace**</span> est alors celle qui cible le 
            <span style="color:orange">**bon public**</span> et qui, du point de vue technique,
            a de fortes chances d’<span style="color:orange">**attirer l’adhésion**</span>.
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            st.markdown('### <span style="color:#527EDB">B- Objectif</span>', unsafe_allow_html=True)
            texte = """
            Dans ce projet, nous nous concentrons sur la <span style="color:orange">**campagne marketing**</span> d'une 
            <span style="color:orange">**banque**</span> pour promouvoir son service de <span style="color:orange">**dépôt à terme**</span>.
            """
            st.markdown(texte, unsafe_allow_html=True)
            texte = """
            L’objectif est de mettre en place un système capable de <span style="color:orange">**prédire**</span> la souscription 
            ou non d’un client à cette offre. 
            \n Ainsi, les efforts menés par la banque en termes de <span style="color:orange">**temps**</span> 
            et de <span style="color:orange">**coûts**</span> seront beaucoup plus orientés de façon <span style="color:orange">**optimale**</span> 
            vers les clients les <span style="color:orange">**plus susceptibles**</span> d’y adhérer.
            """
            st.markdown(texte, unsafe_allow_html=True)

            st.markdown('### <span style="color:#527EDB">C- Approche technique</span>', unsafe_allow_html=True)
            
            texte1 = """
            De façon globale, notre projet vise  à créer un <span style="color:orange">**modèle prédictif**</span> qui va aider 
            la banque à <span style="color:orange">**cibler les bons clients**</span> et à <span style="color:orange">**optimiser ses campagnes**</span> marketing.
            """
            
            texte2 = """
            Ce modèle permettra à la banque d’identifier les <span style="color:orange">**clients susceptibles**</span> 
            de souscrire au service de dépôt à terme ou non. \n
            Et de façon plus <span style="color:#4BB4E6">**_technique_** </span>, il consiste à développer un 
            <span style="color:orange">**modèle de classification binaire (Souscription ou non au dépôt à termes)**</span> qui sera basé sur les 
            <span style="color:orange">**données brutes**</span> 
            collectées par cette banque lors des campagnes marketing. \n
            """
            
            st.markdown(texte1, unsafe_allow_html=True)
            st.markdown(texte2, unsafe_allow_html=True)
            
            st.markdown('###  <span style="color:#527EDB">D- Cadre</span>', unsafe_allow_html=True)
            texte = """
            Nous disposons des données d’une campagne de prospection télémarketing menée par une <span style="color:orange">**banque**</span>. 
            Ces données sont accessibles librement sur différentes plateformes d’apprentissage automatique.
            """
            st.markdown(texte, unsafe_allow_html=True)
            texte = """
            La <span style="color:orange">**qualité**</span> des données est essentielle pour toute analyse. \n 
            ➔ Vérifier la <span style="color:orange">**cohérence**</span>, la <span style="color:orange">**complétude**</span>,
            la <span style="color:orange">**fiabilité**</span> et la <span style="color:orange">**pertinence**</span>
            des informations fournies est une tâche <span style="color:orange">**primordiale**</span> avant toute création de modèle. \n  
            ➔ Des <span style="color:orange">**prétraitements**</span> peuvent être aussi nécessaires pour nettoyer les données et les rendre exploitables.
            """
            st.markdown(texte, unsafe_allow_html=True)
            texte = """
            En effet, nous allons par la suite <span style="color:orange">**explorer**</span> ces données, les <span style="color:orange">**nettoyer**</span> si nécessaire, 
            puis <span style="color:orange">**construire**</span> un modèle prédictif pour aider l’équipe marketing à atteindre ses objectifs.
            """
            st.markdown(texte, unsafe_allow_html=True)
        
        with tabs0[1]:
            st.markdown('## <span style="color:#FF7900">II- Caractéristiques du jeu de données</span>', unsafe_allow_html=True)
            
            texte1 = """
            Nous avons à disposition les données d’une <span style="color:orange">**banque**</span> comportant 
            le résultat de prospection télémarketing et les informations clients.
            Ces données sont en accès libre sur les différentes plateformes d’apprentissage du 
            machine Learning notamment [kaggle](https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset)).  
            """
            texte2 = """
            Ci-dessous les différentes caractéristiques de ce jeu de données : 
            """
            st.markdown(texte1, unsafe_allow_html=True)
            st.write(texte2)
            
            st.markdown('###  <span style="color:#527EDB"> A- Aperçu du dataframe</span>', unsafe_allow_html=True)
            st.dataframe(sampling(df, 5), hide_index=True)
            
            st.markdown('###  <span style="color:#527EDB"> B- Volumétrie</span>', unsafe_allow_html=True)
            st.dataframe(first_infos(df),hide_index=True)
            
            st.markdown('###  <span style="color:#527EDB"> C- Thématiques des variables</span>', unsafe_allow_html=True)
            # Importer une image
            chemin_image = "./ressources/img/tab_variable.png"
            st.image(chemin_image, caption='Déscription des variables', width=700)
            st.markdown('###  <span style="color:#527EDB"> D- Résumé des variables</span>', unsafe_allow_html=True)
            st.dataframe(summarizing(df))
            
            st.markdown('#### <span style="color:#4BB4E6">&nbsp;&nbsp;&nbsp;&nbsp;a) Variables numériques :</span>', unsafe_allow_html=True)

            # show_checkbox = st.checkbox("Afficher le résumé des variables numériques",key="var_num")
            # if show_checkbox:
            
            infos_num_var_st(df)
            texte = """
            La matrice de corrélation ne révèle <span style="color:orange">**pas de relations significatives**</span>
            entre chaque paire de variables numériques, à l'exception de <span style="color:orange">**"pdays"**</span> 
            et <span style="color:orange">**"previous"**</span>, qui montrent une corrélation modérée de 0.507
            (ce qui est <span style="color:orange">**logique selon leurs définitions**</span>)
            """
            st.markdown(texte, unsafe_allow_html=True)

            st.markdown('#### <span style="color:#4BB4E6">&nbsp;&nbsp;&nbsp;&nbsp;b) Variables catégorielles :</span>', unsafe_allow_html=True)

            # show_checkbox = st.checkbox("Afficher le résumé des variables catégorielles", key="var_cat")
            # if show_checkbox:
            infos_cat_var_st(df)
            texte = """Il est alors clair que la variable cible à prédire pour notre analyse est celle nommée <span style="color:orange">"deposit"</span>.
            Elle prend 2 valeurs : <span style="color:orange">**"yes"**</span> si le client a pris le dépôt à terme et <span style="color:orange">**"no"**</span> sinon.
            """
            st.markdown(texte, unsafe_allow_html=True)

            st.markdown('#### <span style="color:#4BB4E6">&nbsp;&nbsp;&nbsp;&nbsp;c) Variable cible :</span>', unsafe_allow_html=True)
            st.markdown(f'Concernant la variable cible {var_cible}, on observe un <span style="color:orange">**léger déséquilibre**</span> sur \
            la répartition de ses modalités  : ', unsafe_allow_html=True)
            plot_variable_cible_px(df, var_cible)

    if page == pages[1] : 
        tab_1 = ["**TRANSFORMATION**", "**DATASET AFTER TRANSFORMATION**"
                 ,"**VISUALIZATION & STATS**", "**PERSONA : SUBSCRIBER PROFILE**"]        

        # Vérifier si le fichier existe et le charger
        css_tab_content = load_css(css_tab_file_path)
        st.markdown(f"<style>{css_tab_content}</style>", unsafe_allow_html=True)
        
        # Initialiser l'état de l'onglet
        if 'active_tab' not in st.session_state:
            st.session_state.active_tab = 2
            
        active_index = st.session_state.active_tab

        tabs1 = st.tabs(tab_1)

        with tabs1[0] :
            st.markdown('## <span style="color:#FF7900">III- Transformation pour visualisation</span>', unsafe_allow_html=True)

            texte = """
            L'objectif est ici de <span style="color:orange">**prendre des décisions**</span> sur certaines variables et observations, d'en améliorer certaines pour une <span style="color:orange">**meilleure visualisation**</span> 
            afin de dégager des <span style="color:orange">**informations pertinentes**</span> sur le jeu de données à notre disposition.
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            st.markdown('####  <span style="color:#527EDB">1- Cas de valeurs inconnues</span>', unsafe_allow_html=True)
            texte = """
            On constate à première vue, que le jeu de données ne contient <span style="color:orange">**ni doublons**</span>
            <span style="color:orange">**ni valeurs manquantes**</span>. 
            Cependant, la présence de valeurs <span style="color:orange">**"unknown"**</span> dans certaines variables requiert 
            une attention particulière afin d’assurer la <span style="color:orange">**qualité**</span> de toutes les analyses ultérieures.
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            texte = """
            ##### &#10148; Si on regarde de près les variables <span style="color:orange">**"poutcome"**</span> \
            et <span style="color:orange">**"contact"**</span> :  
            """
            st.markdown(texte, unsafe_allow_html=True)

            col_names =[ 'poutcome', 'contact']
            # afficher_graphiques_donut_st_unknown(df, col_names)
            afficher_graphiques_donut_st_unknown_px(df, col_names)

            texte = """
            Un pourcentage **significatif** de valeurs <span style="color:orange">**"unknown"**</span> est présent dans ces variables 
            (**79%** pour **poutcome [unknown + other]** et **21%** pour **contact**), ce qui les rend <span style="color:orange">**non pertinentes**</span>.
            Elles seront donc <span style="color:orange">**exclues**</span> du reste du projet.   
            """
            st.markdown(texte, unsafe_allow_html=True)

            texte = """
            ##### &#10148; Si on prend le cas des variables <span style="color:orange">**"job"**</span> \
            et <span style="color:orange">**"education"**</span>  
            """
            st.markdown(texte, unsafe_allow_html=True)

            col_names =[ 'job', 'education']

            # afficher_hist_st_unknown(df, col_names)
            afficher_hist_st_unknown_px(df, col_names)
            texte = """
            Les variables <span style="color:orange;">**"job"**</span> et <span style="color:orange;">**"education"**</span>
            sont <span style="color:orange">**importantes**</span> pour caractériser le profil des clients susceptibles de souscrire à un dépôt à terme. 
            Heureusement, le nombre de cette modalité « unknown » est relativement <span style="color:orange">**faible (moins de 5 %)**</span>. 
            Pour la suite de l’analyse, nous les <span style="color:orange;">**filtrerons**</span> simplement du jeu de données.
            """

            st.write(texte, unsafe_allow_html=True)

            st.markdown('###  <span style="color:#527EDB">2- Cas de valeurs extrêmes :</span>', unsafe_allow_html=True)

            texte = """
            Malgré la <span style="color:orange;">**qualité**</span> de notre jeu de données, certaines variables 
            comportent des valeurs <span style="color:orange;">**extrêmes**</span>. 
            \n Bien que ces valeurs soient <span style="color:orange;">**valides**</span>,
            nous avons choisi de les <span style="color:orange;">**traiter**</span>
            dans un souci d'<span style="color:orange;">**amélioration**</span> de la <span style="color:orange;">**visualisation**</span> 
            et de l'<span style="color:orange;">**analyse**</span> des données.
            \n Pour ce faire, nous avons créé des <span style="color:orange;">**classes**</span> de variables en utilisant la méthode 
            <span style="color:orange;">**« cut »**</span> de pandas, en nous appuyant sur les notions de
            <span style="color:orange;">**quartile**</span> et de <span style="color:orange;">**limite interquartile statistique**</span>.
            """
            st.write(texte, unsafe_allow_html=True)
            
            st.write("Ces variables sont les suivantes :")
            
            texte = f"""
            ##### <span style="color:#527EDB">**&#10148; <u>age_class**</u></span> ({df_viz['age_class'].nunique()} modalités) :"""
            st.markdown(texte, unsafe_allow_html=True)

            texte = f"""
            Classe issue de la variable « age » avec <span style="color:orange">**5 ans**</span>
            comme <span style="color:orange">**intervalle**</span> : """
            st.markdown(texte, unsafe_allow_html=True)

            code = """
            df['age_class'] = pd.cut(x = df['age'], bins = [18, 25, 30, 35, 40, 45, 50, 55, 60,95],
                                    labels=["a_-25ans]","b_]25-30ans]", "c_]30-35ans]",
                                            "d_]35-40ans]","e_[40-45ans]","f_[45-50ans]",
                                            "g_[50-55ans]","h_[55-60ans]","i_[+60ans]"],
                                    include_lowest=True)
            """
            
            st.code(code, language='python') 

            texte = f"""
            ##### <span style="color:#527EDB">**&#10148; <u>duration_class**</u></span> ({df_viz['duration_class'].nunique()} modalités) : """
            st.markdown(texte, unsafe_allow_html=True)
            
            texte = f"""
            Classe issue de la variable « duration » convertie en minutes et utilisant la notion de 
            <span style="color:orange">**limite interquartile**</span> pour <span style="color:orange">**éliminer**</span>
            l’effet des <span style="color:orange">**valeurs**</span> extrêmement <span style="color:orange">**élevées**</span> : """
            st.markdown(texte, unsafe_allow_html=True)

            code = """
            # Création classe duration en Minutes
            duration_minutes = (df['duration'] / 60).astype(int)
            min_value, q1_value, median_value, mean_value, q3_value, max_value, iqr_, limite_iqr = create_stats_colonne(df.assign(duration_Mn=duration_minutes), "duration_Mn")
            df['duration_class'] = pd.cut(duration_minutes,
                                        bins=[min_value, 1, 2, 4, 6, 8, limite_iqr,max_value],
                                        labels=['a_[-1Mn]', 'b_]1-2Mn]' , 'c_]2-4Mn]', 'd_]4-6Mn]',
                                                'e_]6-8Mn]', f'f_]8Mn-{limite_iqr}Mn]', f'g_]+{limite_iqr}Mn]'],
                                        include_lowest=True)
            """
            
            st.code(code, language='python') 

            texte = f"""
            ##### <span style="color:#527EDB">**&#10148; <u>balance_class**</u></span> ({df_viz['balance_class'].nunique()} modalités) :"""
            st.markdown(texte, unsafe_allow_html=True)

            texte = f"""
            Classe issue de la variable « balance » utilisant la notion des <span style="color:orange">**quartiles statistiques**</span> 
            pour éliminer l’effet des soldes <span style="color:orange">**négatifs**</span> et ceux <span style="color:orange">**très élevés**</span> :"""
            st.markdown(texte, unsafe_allow_html=True)

            code = """
            df['balance_class'] = pd.cut(df['balance'],
                                        bins=[min_value, 0, q1_value, median_value, mean_value, limite_iqr, max_value],
                                        labels=['a_Negatif_null', f'b_]Inf_{q1_value}]', f'c_]{q1_value}-{median_value}]',
                                                f'd_]{median_value}-{mean_value}]',f'e_]{mean_value}-{limite_iqr}]',
                                                f'f_]+{limite_iqr}]'],
                                        include_lowest=True)
            """
            
            st.code(code, language='python') 

            texte = f"""
            ##### <span style="color:#527EDB">**&#10148; <u>pdays_class**</u></span> ({df_viz['pdays_class'].nunique()} modalités) :"""
            st.markdown(texte, unsafe_allow_html=True)

            texte = f"""
            Classe issue de la variable « pdays » utilisant la notion de <span style="color:orange">**limite interquartile statistique**</span>
            pour éliminer l’effet des valeurs <span style="color:orange">**trop hautes**</span> :"""
            st.markdown(texte, unsafe_allow_html=True)

            code = """
            df['pdays_class'] = pd.cut(df['pdays'],
                                        bins=[min_value, limite_iqr, max_value],
                                        labels=[f'a_]Inf_{limite_iqr}]', 
                                                f'b_]+{limite_iqr}]'],
                                        include_lowest=True)
            """
            st.code(code, language='python') 

            texte = f"""
            ##### <span style="color:#527EDB">**&#10148; <u>previous_class**</u></span> ({df_viz['previous_class'].nunique()} modalités) :"""
            st.markdown(texte, unsafe_allow_html=True)

            texte = f"""
            Classe issue de la variable « previous » utilisant la notion de <span style="color:orange">**limite interquartile**</span>
            pour éliminer l’effet des valeurs <span style="color:orange">**très élevées**</span> :"""
            st.markdown(texte, unsafe_allow_html=True)
            code = """
            df['previous_class'] = pd.cut(df['previous'],
                                        bins=[min_value, limite_iqr, max_value],
                                        labels=[f'a_]Inf_{limite_iqr}]', 
                                                f'b_]+{limite_iqr}]'],
                                        include_lowest=True)
            """
            st.code(code, language='python')                           
            
            texte = f"""
            ##### <span style="color:#527EDB">**&#10148; <u>campaign_class**</u></span> ({df_viz['campaign_class'].nunique()} modalités) :"""
            st.markdown(texte, unsafe_allow_html=True)

            texte = f"""
            Classe issue de la variable « campaign » avec regroupement des campagnes <span style="color:orange">**supérieures à 6**</span>,
            et donc éliminer l’effet du nombre <span style="color:orange">**très élevé**</span> de campagnes :"""
            st.markdown(texte, unsafe_allow_html=True)

            code = """
            df['campaign_class'] = df['campaign'].apply(lambda x: '6+' if x >= limite_iqr else '3-5' if x >= 3 else str(x))
            """
            st.code(code, language='python') 

            # # Traitement des variables
            # df = pd.read_csv('./Sources/fichier/df_viz.csv', sep=";")
        
        with tabs1[1] :
            st.markdown('## <span style="color:#FF7900">IV- Jeu de données après prétraitement</span>', unsafe_allow_html=True)

            texte2 = """
            Ci-dessous à présent les différentes caractéristiques du jeu de données après les différents traitements : 
            """
            st.markdown('###  <span style="color:#527EDB"> 1- Aperçu du dataframe</span>', unsafe_allow_html=True)
            
            show_checkbox = st.checkbox("Afficher un aperçu du dataframe",key="keybox7")
            if show_checkbox:
                st.session_state.active_tab = 1
                st.dataframe(sampling(df_viz, 5), hide_index=True)
            st.markdown('###  <span style="color:#527EDB"> 2- Volumétrie</span>', unsafe_allow_html=True)
            st.dataframe(first_infos(df_viz),hide_index=True)
            # volumetrie_ = first_infos(df_viz).reset_index()
            # st.write(volumetrie_.to_html(index=False, escape=False), unsafe_allow_html=True)

            st.markdown('###  <span style="color:#527EDB"> 3- Résumé des variables</span>', unsafe_allow_html=True)
            st.dataframe(summarizing(df_viz))

            st.markdown('#### <span style="color:#4BB4E6">&nbsp;&nbsp;&nbsp;&nbsp;a) Variables numériques :</span>', unsafe_allow_html=True)
            
            texte = """
            Il n'y a presque aucun changement concernant les variables numériques, 
            à l'exception de l'ajout de "duration_Mn" qui n'est que la conversion de "duration" en minutes..
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            show_checkbox = st.checkbox("Afficher le résumé des variables numériques",key="keybox6")
            if show_checkbox:
                st.session_state.active_tab = 1
                infos_num_var_st(df_viz)

            texte = """
            La matrice de corrélation ne révèle <span style="color:orange">**pas de relations significatives**</span>
            entre chaque paire de variables numériques, à l'exception de <span style="color:orange">**"pdays"**</span> 
            et <span style="color:orange">**"previous"**</span>, qui montrent une corrélation modérée de 0.509
            (ce qui est <span style="color:orange">**logique selon leurs définitions**</span>).
            """
            st.markdown(texte, unsafe_allow_html=True)

            st.markdown('#### <span style="color:#4BB4E6">&nbsp;&nbsp;&nbsp;&nbsp;b) Variables catégorielles _(répartition après rajout des classes)_:</span>', unsafe_allow_html=True)
            show_checkbox = st.checkbox("Afficher le résumé des variables catégorielles",key="keybox5")
            if show_checkbox:
                st.session_state.active_tab = 1
                infos_cat_var_st(df_viz)
            texte = f'Regardons maintenant la répartition de la variable cible <span style="color:orange">"{var_cible}"</span> \
            après ces modifications dans le dataframe :'
            st.markdown(texte, unsafe_allow_html=True)

            st.markdown('#### <span style="color:#4BB4E6">&nbsp;&nbsp;&nbsp;&nbsp;c) Variable cible _(répartition après modification du jeu de données)_ : </span>', unsafe_allow_html=True)
            texte = """
            On constate toujours ce <span style="color:orange">**léger déséquilibre**</span> sur la distribution de la variable cible. \
            \n Ainsi, les <span style="color:orange">**prétraitements**</span> effectués pour la <span style="color:orange">**visualisation
            n'ont pas modifié**</span> la structure <span style="color:orange">**initiale**</span> de cette variable.
            """
            st.markdown(texte, unsafe_allow_html=True)
            # plot_variable_cible(df_viz, var_cible)
            plot_variable_cible_px(df_viz, var_cible)

            table_stat = test_stat(df_viz, var_cible, 0.05)

        with tabs1[2] :
            st.markdown('## <span style="color:#FF7900">V- Visualisations et statistiques</span>', unsafe_allow_html=True)

            texte = """
            L’objectif est ici de mettre en évidence le <span style="color:orange">**profil type**</span> 
            de clients susceptibles de souscrire au dépôt à terme à travers les différentes <span style="color:orange">**variables explicatives**</span>.
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            # Options with Unicode icons
            options = [
                "🧑 Clients",
                "💰 Finance",
                "📞 Contact",
                "🎯 Campagne"
            ]

            # Radio button with options
            theme_variable = st.radio(
                "**➔ Sélection du thème de variables à analyser**",
                options, 
                captions = ["Variables d'identification clients", "Variables relatives à la Finance clients", "Variables relatives au contact clients", "Variables relatives aux campagnes marketing"]
            )

            # show_checkbox = st.checkbox("Les variables d\'identification clients",key="identif_clients")
                
            if theme_variable == "🧑 Clients":
                st.session_state.active_tab = 2

                st.markdown('###  <span style="color:#527EDB"> A- Les variables d\'identification clients</span>', unsafe_allow_html=True)
                
                # Votre code ici
                col_init = 'age'
                col_name = 'age_class'
                texte1 = f"""
                #### &#10148; Variables <span style="color:orange">{col_init}</span> et <span style="color:orange">{col_name}</span> 
                """
                texte2 = f"""
                #### &#10148; Variable <span style="color:orange">{col_init}</span>  
                """
                texte = texte2 if col_init == col_name else texte1
                st.markdown(texte, unsafe_allow_html=True)
                
                # show_checkbox = st.checkbox("Distribution",key="keybox4")
                # if show_checkbox:
                st.markdown(f'#####  <span style="color:#4BB4E6">&nbsp;&nbsp;&nbsp;&nbsp;✓ Distribution  :</span>', unsafe_allow_html=True)
                texte = f"""
                Comme vu dans les précédentes analyses, la variable {col_init} présente des valeurs aberrantes. 
                D'où la création de la variable {col_name}. 
                """
                st.markdown(texte, unsafe_allow_html=True)
                texte = f"""
                Ci-dessous la distribution de la variable <span style="color:orange">**{col_name}**</span> au global et 
                suivant la variable cible <span style="color:orange">**{var_cible}**</span>
                """
                st.markdown(texte, unsafe_allow_html=True)
                visual_hist_st_px(df_viz,  col_name, var_cible)
                table_stat = test_stat(df_viz, var_cible, 0.05)
                pvalue = table_stat.loc[col_name, 'p_value']

                # show_checkbox = st.checkbox("Test statistique",key="keybox2")
                # if show_checkbox:
                st.markdown(f'#####  <span style="color:#4BB4E6">&nbsp;&nbsp;&nbsp;&nbsp;✓ Liaison entre la variable \
                            explicative et la variables cible "{var_cible}"  :</span>', unsafe_allow_html=True)
                texte = f"""
                En réalisant un <span style="color:orange">**test statistique**</span> entre cette variable
                <span style="color:orange">**"age_class"**</span> et la variable cible <span style="color:orange">**"deposit"**</span>
                (dans ce cas un test d'indépendance de <span style="color:orange">**chi2**</span>),
                nous obtenons un <span style="color:orange">**p-value**</span> de <span style="color:orange">**{pvalue}**</span>
                qui est nettement <span style="color:orange">**inférieur à 0.05**</span>.
                \n Cela confirme de manière mathématique l’existence d’un
                <span style="color:orange">**lien significatif**</span> entre ces 2 variables.
                """
                st.markdown(texte, unsafe_allow_html=True)
                # texte = f"""
                # <span style="color:yellow">**➜ C'est aussi le cas pour toutes les autres variables analysées 
                # dans ce projet (p-value < 0.05)</span>**.
                # """
                # st.markdown(texte, unsafe_allow_html=True)

                st.warning('C\'est aussi le cas pour toutes les autres variables analysées \
                dans ce projet (p-value < 0.05)', icon="✔️")

                # show_checkbox = st.checkbox("Conclusion",key="keybox3")
                # if show_checkbox:

                st.markdown(f'#####  <span style="color:#4BB4E6">&nbsp;&nbsp;&nbsp;&nbsp;✓ Conclusion pour cette variable {col_name} :</span>', unsafe_allow_html=True)
                texte = f"""
                Du point de vue global, la <span style="color:orange">**majorité**</span> des clients de la banque se situe
                dans la tranche d'âge <span style="color:orange">**]30-35ans]**</span>.
                """
                st.markdown(texte, unsafe_allow_html=True)
                texte = f"""
                Malgré cela, ce sont les tranches d'âge <span style="color:orange">**]18-30ans[ (dans une certaine mesure)**</span> et 
                <span style="color:orange">**[+60ans[ (particulièrement)**</span> qui montrent un 
                <span style="color:orange">**intérêt plus marqué**</span> pour le dépôt à terme.
                """
                st.markdown(texte, unsafe_allow_html=True)
                # Vairable job
                col_init = 'job'
                col_name = 'job'
                texte1 = f"""
                #### &#10148; Variables <span style="color:orange">{col_init}</span> et <span style="color:orange">{col_name}</span> 
                """
                texte2 = f"""
                #### &#10148; Variable <span style="color:orange">{col_init}</span>  
                """
                texte = texte2 if col_init == col_name else texte1
                st.markdown(texte, unsafe_allow_html=True)
                
                # show_checkbox = st.checkbox("Distribution", key="Distribution2")
                # if show_checkbox:
                texte = f"""
                Ci-dessous la distribution de la variable <span style="color:orange">**{col_name}**</span> au global et 
                suivant la variable cible <span style="color:orange">**{var_cible}**</span>
                """
                st.markdown(texte, unsafe_allow_html=True)

                visual_hist_st_px(df_viz,  col_name, var_cible)
                
                # show_checkbox = st.checkbox("Conclusion", key="Conclusion2")
                # if show_checkbox:
                texte = f"""
                Du point de vue global, la <span style="color:orange">**majorité**</span> 
                des clients de la banque exerce des métiers dans les domaines de l’ 
                <span style="color:orange">**administration, blue-collar, technicien et surtout le management**</span>.
                \n Cependant, il est intéressant de constater que les clients les plus enclins à souscrire à un dépôt à terme sont 
                surtout <span style="color:orange">**les retraités**</span> et <span style="color:orange">**étudiants**</span>
                """
                st.markdown(texte, unsafe_allow_html=True)

                # Vairable marital
                col_init = 'marital'
                col_name = 'marital'
                texte1 = f"""
                #### &#10148; Variables <span style="color:orange">{col_init}</span> et <span style="color:orange">{col_name}</span> 
                """
                texte2 = f"""
                #### &#10148; Variable <span style="color:orange">{col_init}</span>  
                """
                texte = texte2 if col_init == col_name else texte1
                st.markdown(texte, unsafe_allow_html=True)
                
                # show_checkbox = st.checkbox("Distribution", key="Distribution3")
                # if show_checkbox:
                texte = f"""
                Ci-dessous la distribution de la variable <span style="color:orange">**{col_name}**</span> au global et 
                suivant la variable cible <span style="color:orange">**{var_cible}**</span>
                """
                st.markdown(texte, unsafe_allow_html=True)

                visual_hist_st_px(df_viz,  col_name, var_cible)

                # show_checkbox = st.checkbox("Conclusion", key="Conclusion3")
                # if show_checkbox:
                texte = f"""
                Du point de vue global, la <span style="color:orange">**majorité**</span> des clients de la banque sont 
                <span style="color:orange">**mariés**</span>. 
                \n Toutefois, les <span style="color:orange">**célibataires**</span> sont 
                davantage attirés par le dépôt à terme.. 
                """
                st.markdown(texte, unsafe_allow_html=True)

                # Vairable education
                col_init = 'education'
                col_name = 'education'
                texte1 = f"""
                #### &#10148; Variables <span style="color:orange">{col_init}</span> et <span style="color:orange">{col_name}</span> 
                """
                texte2 = f"""
                #### &#10148; Variable <span style="color:orange">{col_init}</span>  
                """
                texte = texte2 if col_init == col_name else texte1
                st.markdown(texte, unsafe_allow_html=True)
                
                # show_checkbox = st.checkbox("Distribution", key="Distribution4")
                # if show_checkbox:
                texte = f"""
                Ci-dessous la distribution de la variable <span style="color:orange">**{col_name}**</span> au global et 
                suivant la variable cible <span style="color:orange">**{var_cible}**</span>
                """
                st.markdown(texte, unsafe_allow_html=True)

                visual_hist_st_px(df_viz,  col_name, var_cible)

                # show_checkbox = st.checkbox("Conclusion", key="Conclusion4")
                # if show_checkbox:
                texte = f"""
                Du point de vue global, la <span style="color:orange">**majorité**</span> des clients de la banque 
                ont un niveau d'éducation <span style="color:orange">**secondaire**</span>. 
                \n Néanmoins, les clients ayant un niveau d'éducation <span style="color:orange">**tertiaire**</span>
                montrent un peu <span style="color:orange">**plus d’intérêt**</span> pour le dépôt à terme.
                """
                st.markdown(texte, unsafe_allow_html=True)
            
            # show_checkbox = st.checkbox("Les variables  relatives à la finance du client",key="finance_clients")
                
            if theme_variable == "💰 Finance":
                
                st.session_state.active_tab = 2

                st.markdown('###  <span style="color:#527EDB"> B- Les variables relatives à la finance du client</span>', unsafe_allow_html=True)

                # Vairable balance
                col_init = 'balance'
                col_name = 'balance_class'
                texte1 = f"""
                #### &#10148; Variables <span style="color:orange">{col_init}</span> et <span style="color:orange">{col_name}</span> 
                """
                texte2 = f"""
                #### &#10148; Variable <span style="color:orange">{col_init}</span>  
                """
                texte = texte2 if col_init == col_name else texte1
                st.markdown(texte, unsafe_allow_html=True)

                # show_checkbox = st.checkbox("Distribution", key="Distribution6")
                # if show_checkbox:
                texte = f"""
                Ci-dessous la distribution de la variable <span style="color:orange">**{col_name}**</span> au global et 
                suivant la variable cible <span style="color:orange">**{var_cible}**</span>
                """
                st.markdown(texte, unsafe_allow_html=True)

                visual_hist_st_px(df_viz,  col_name, var_cible)

                # show_checkbox = st.checkbox("Conclusion", key="Conclusion6")
                # if show_checkbox:
                texte = f"""
                Du point de vue global, la <span style="color:orange">**plupart**</span> des clients ont 
                une balance de <span style="color:orange">**inférieure à 1 517**</span>. 
                \n Il est intéressant de noter que les clients les plus enclins à souscrire à un dépôt à terme sont ceux dont la 
                <span style="color:orange">**balance est supérieure**</span> à ce seuil.
                """
                st.markdown(texte, unsafe_allow_html=True)

                # Vairable housing
                col_init = 'housing'
                col_name = 'housing'
                texte1 = f"""
                #### &#10148; Variables <span style="color:orange">{col_init}</span> et <span style="color:orange">{col_name}</span> 
                """
                texte2 = f"""
                #### &#10148; Variable <span style="color:orange">{col_init}</span>  
                """
                texte = texte2 if col_init == col_name else texte1
                st.markdown(texte, unsafe_allow_html=True)

                # show_checkbox = st.checkbox("Distribution", key="Distribution7")
                # if show_checkbox:
                texte = f"""
                Ci-dessous la distribution de la variable <span style="color:orange">**{col_name}**</span> au global et 
                suivant la variable cible <span style="color:orange">**{var_cible}**</span>
                """
                st.markdown(texte, unsafe_allow_html=True)

                visual_hist_st_px(df_viz,  col_name, var_cible)

                # show_checkbox = st.checkbox("Conclusion", key="Conclusion7")
                # if show_checkbox:
                texte = f"""
                Du point de vue global, les modalités de cette variable sont <span style="color:orange">**très peu déséquilibrées**</span>.
                \n Les clients plus enclins à souscrire à un dépôt à terme sont ceux <span style="color:orange">**sans prêt logement**</span>.
                """
                st.markdown(texte, unsafe_allow_html=True)

                # Vairable loan
                col_init = 'loan'
                col_name = 'loan'
                texte1 = f"""
                #### &#10148; Variables <span style="color:orange">{col_init}</span> et <span style="color:orange">{col_name}</span> 
                """
                texte2 = f"""
                #### &#10148; Variable <span style="color:orange">{col_init}</span>  
                """
                texte = texte2 if col_init == col_name else texte1
                st.markdown(texte, unsafe_allow_html=True)

                # show_checkbox = st.checkbox("Distribution", key="Distribution8")
                # if show_checkbox:
                texte = f"""
                Ci-dessous la distribution de la variable <span style="color:orange">**{col_name}**</span> au global et 
                suivant la variable cible <span style="color:orange">**{var_cible}**</span>
                """
                st.markdown(texte, unsafe_allow_html=True)

                visual_hist_st_px(df_viz,  col_name, var_cible)

                # show_checkbox = st.checkbox("Conclusion", key="Conclusion8")
                # if show_checkbox:
                texte = f"""
                Du point de vue global, la <span style="color:orange">**majorité**</span> des clients de cette banque
                n'ont <span style="color:orange">**pas de prêt en cours**</span>.
                \n L'analyse de cette variable par rapport au dépôt à terme <span style="color:orange">**ne montre pas de tendance pertinente**</span>.
                """
                st.markdown(texte, unsafe_allow_html=True)
                
            # show_checkbox = st.checkbox("Les variables  relatives aux contacts clients",key="contact_clients")
                
            if theme_variable == "📞 Contact":
                
                st.session_state.active_tab = 2

                st.markdown('###  <span style="color:#527EDB"> C- Les variables relatives aux contacts clients</span>', unsafe_allow_html=True)
                # Vairable month
                col_init = 'month'
                col_name = 'month'
                texte1 = f"""
                #### &#10148; Variables <span style="color:orange">{col_init}</span> et <span style="color:orange">{col_name}</span> 
                """
                texte2 = f"""
                #### &#10148; Variable <span style="color:orange">{col_init}</span>  
                """
                texte = texte2 if col_init == col_name else texte1
                st.markdown(texte, unsafe_allow_html=True)

                # show_checkbox = st.checkbox("Distribution", key="Distribution9")
                # if show_checkbox:
                texte = f"""
                Ci-dessous la distribution de la variable <span style="color:orange">**{col_name}**</span> au global et 
                suivant la variable cible <span style="color:orange">**{var_cible}**</span>
                """
                st.markdown(texte, unsafe_allow_html=True)
                visual_hist_st_px(df_viz,  col_name, var_cible)

                # show_checkbox = st.checkbox("Conclusion", key="Conclusion9")
                # if show_checkbox:
                texte = f"""
                Du point de vue global, la <span style="color:orange">**majorité**</span> des contacts clients ont été établis en mai.
                \n Cependant, les campagnes réalisées en <span style="color:orange">**mars, septembre, octobre et décembre**</span>
                ont été les plus propices à la souscription du service de dépôt à terme.
                """
                st.markdown(texte, unsafe_allow_html=True)

                # Vairable duration
                col_init = 'duration'
                col_name = 'duration_class'
                texte1 = f"""
                #### &#10148; Variables <span style="color:orange">{col_init}</span> et <span style="color:orange">{col_name}</span> 
                """
                texte2 = f"""
                #### &#10148; Variable <span style="color:orange">{col_init}</span>  
                """
                texte = texte2 if col_init == col_name else texte1
                st.markdown(texte, unsafe_allow_html=True)

                # show_checkbox = st.checkbox("Distribution", key="Distribution10")
                # if show_checkbox:
                texte = f"""
                Ci-dessous la distribution de la variable <span style="color:orange">**{col_name}**</span> au global et 
                suivant la variable cible <span style="color:orange">**{var_cible}**</span>
                """
                st.markdown(texte, unsafe_allow_html=True)

                visual_hist_st_px(df_viz,  col_name, var_cible)
                
                # show_checkbox = st.checkbox("Conclusion", key="Conclusion10")
                # if show_checkbox:
                texte = f"""
                Du point de vue global, la <span style="color:orange">**plupart**</span> des clients ont été contactés
                pour des échanges d’une durée <span style="color:orange">**inférieure à 4Mn**</span>. 
                \n Cependant, lorsque la durée de l'échange <span style="color:orange">**dépasse 6Mn**</span>, 
                on observe une <span style="color:orange">**augmentation de la propension**</span> des clients
                <span style="color:orange">**à opter**</span> pour un dépôt à terme
                """
                st.markdown(texte, unsafe_allow_html=True)
                
            # show_checkbox = st.checkbox("Les variables relatives aux campagnes de la banque",key="campagne_clients")
                
            if theme_variable == "🎯 Campagne":
                
                st.session_state.active_tab = 2

                st.markdown('###  <span style="color:#527EDB"> C- Les variables relatives aux campagnes de la banque</span>', unsafe_allow_html=True)

                # Vairable campaign
                col_init = 'campaign'
                col_name = 'campaign_class'
                texte1 = f"""
                #### &#10148; Variables <span style="color:orange">{col_init}</span> et <span style="color:orange">{col_name}</span> 
                """
                texte2 = f"""
                #### &#10148; Variable <span style="color:orange">{col_init}</span>  
                """
                texte = texte2 if col_init == col_name else texte1
                st.markdown(texte, unsafe_allow_html=True)

                # show_checkbox = st.checkbox("Distribution", key="Distribution11")
                # if show_checkbox:
                texte = f"""
                Ci-dessous la distribution de la variable <span style="color:orange">**{col_name}**</span> au global et 
                suivant la variable cible <span style="color:orange">**{var_cible}**</span>
                """
                st.markdown(texte, unsafe_allow_html=True)

                visual_hist_st_px(df_viz,  col_name, var_cible)

                # show_checkbox = st.checkbox("Conclusion", key="Conclusion11")
                # if show_checkbox:
                texte = f"""
                Les clients contactés <span style="color:orange">**une fois**</span> sont 
                <span style="color:orange">**majoritaires**</span> 
                et se montrent particulièrement <span style="color:orange">**enclins à opter**</span> pour le dépôt à terme.
                """
                st.markdown(texte, unsafe_allow_html=True)

                # Vairable pdays
                col_init = 'pdays'
                col_name = 'pdays_class'
                texte1 = f"""
                #### &#10148; Variables <span style="color:orange">{col_init}</span> et <span style="color:orange">{col_name}</span> 
                """
                texte2 = f"""
                #### &#10148; Variable <span style="color:orange">{col_init}</span>  
                """
                texte = texte2 if col_init == col_name else texte1
                st.markdown(texte, unsafe_allow_html=True)

                # show_checkbox = st.checkbox("Distribution", key="Distribution12")
                # if show_checkbox:
                texte = f"""
                Ci-dessous la distribution de la variable <span style="color:orange">**{col_name}**</span> au global et 
                suivant la variable cible <span style="color:orange">**{var_cible}**</span>
                """
                st.markdown(texte, unsafe_allow_html=True)

                visual_hist_st_px(df_viz,  col_name, var_cible)

                # show_checkbox = st.checkbox("Conclusion", key="Conclusion12")
                # if show_checkbox:
                texte = f"""
                Les clients contactés <span style="color:orange">**depuis 34j**</span> représentent la 
                <span style="color:orange">**majorité**</span>, mais ceux qui ont été contactés 
                <span style="color:orange">**au-delà**</span> de cette période sont davantage
                <span style="color:orange">**enclins à souscrire**</span> à un dépôt à terme.
                """
                st.markdown(texte, unsafe_allow_html=True)

                # Vairable previous
                col_init = 'previous'
                col_name = 'previous_class'
                texte1 = f"""
                #### &#10148; Variables <span style="color:orange">{col_init}</span> et <span style="color:orange">{col_name}</span> 
                """
                texte2 = f"""
                #### &#10148; Variable <span style="color:orange">{col_init}</span>  
                """
                texte = texte2 if col_init == col_name else texte1
                st.markdown(texte, unsafe_allow_html=True)

                # show_checkbox = st.checkbox("Distribution", key="Distribution13")
                # if show_checkbox:
                texte = f"""
                Ci-dessous la distribution de la variable <span style="color:orange">**{col_name}**</span> au global et 
                suivant la variable cible <span style="color:orange">**{var_cible}**</span>
                """
                st.markdown(texte, unsafe_allow_html=True)

                visual_hist_st_px(df_viz,  col_name, var_cible)

                # show_checkbox = st.checkbox("Conclusion", key="Conclusion13")
                # if show_checkbox:
                texte = f"""
                Les clients contactés <span style="color:orange">**moins de 2 fois durant la précédente campagne**</span>
                sont <span style="color:orange">**en majorité**</span>.
                \n En revanche, bien que la modalité soit moins fréquente, ceux ayant été contactés 
                <span style="color:orange">**plus de 2 fois**</span> se révèlent être les 
                <span style="color:orange">**plus favorables**</span> au dépôt à terme.
                """
                st.markdown(texte, unsafe_allow_html=True)
        
        with tabs1[3] : 
            st.markdown('## <span style="color:#085EBD"> V- PERSONA: POTENTIEL SOUSCRIPTEUR</span>', unsafe_allow_html=True)

            texte = f"""
                Il s'agit ici de résumer le <span style="color:orange">**profil type**</span> de client susceptible 
                de souscrire au service <span style="color:orange">**dépôt à terme**</span> de la banque : 
                """
            st.markdown(texte, unsafe_allow_html=True)
            # Importer une image
            chemin_image = "./ressources/img/tab_persona_soucripteur.png"
            st.image(chemin_image, caption='persona souscripteur', use_column_width=True)

    
    if page == pages[2] :
            
        tab_2 = ["**PREPROCESSING**", "**MODELISATION BASIQUE**", "**MODELISATION AVEC OPTIMISATION DES PARAMETRES**", "**SYNTHESE DES MODELES**"]
        
        css_tab_content = load_css(css_tab_file_path)
        st.markdown(f"<style>{css_tab_content}</style>", unsafe_allow_html=True)

        tabs2  = st.tabs(tab_2)
        
        # Initialiser l'état de l'onglet
        if 'active_tab' not in st.session_state:
            st.session_state.active_tab = 2
            
        active_index = st.session_state.active_tab

        with tabs2[0]:
            
            # if active_index == 0:
                
            st.markdown('## <span style="color:#FF7900">VI-	Preprocessing </span>', unsafe_allow_html=True)

            texte = """
            A ce niveau, avant de faire la modélisation, nous sommes passés par trois étapes importantes :
            """
            st.markdown(texte, unsafe_allow_html=True)

            st.markdown('###  <span style="color:#527EDB">1- Suppression des variables non explicatives et des NA</span>', unsafe_allow_html=True)

            texte = """
            A la suite des analyses détaillées dans les étapes précedantes, nous avons choisi de réaliser les opérations suivantes :
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            texte = """
            ##### &#10148; <span style="color:orange">**Suppression**</span> des variables <span style="color:orange">**"poutcome"**</span> \
            et <span style="color:orange">**"contact"**</span> :  
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            # show_checkbox = st.checkbox("a)- Suppression des variables « poutcome » & « contact » :")
            # if show_checkbox:
            code = """
            # Suppression des variables poutcome et contact
            df = df.drop(['poutcome','contact'],axis=1)
            """
            st.code(code, language='python')

            df_sup_var = df.drop(['poutcome','contact'],axis=1)

            texte = f"""
            La taille restante de notre jeu de données à ce stade est : 
            <span style="color:orange">**{df_sup_var.shape[0]}**</span> lignes x  <span style="color:orange">**{df_sup_var.shape[1]}**</span> variables
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            texte = """
            ##### &#10148; <span style="color:orange">**Suppression**</span> des enregistrements <span style="color:orange">**« unknown »**</span> \
            au niveau des variables <span style="color:orange">**« job »**</span> & <span style="color:orange">**« education »**</span> :  
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            # show_checkbox = st.checkbox("b)- Suppression des enregistrements « unknown » au niveau des variables « job » & « education ». :")
            # if show_checkbox:
            code = """
            # Suppression des lignes en "unknown" sur job et education
            df = df[df['job']!='unknown']
            df = df[df['education']!='unknown']
            """
            st.code(code, language='python')

            df_sup_row = df.drop(['poutcome','contact'],axis=1)
            df_sup_row = df_sup_row[df_sup_row['job']!='unknown']
            df_sup_row = df_sup_row[df_sup_row['education']!='unknown']

            texte = f"""
            La taille restante de notre jeu de données à ce stade est : 
            <span style="color:orange">**{df_sup_row.shape[0]}**</span> lignes x  <span style="color:orange">**{df_sup_row.shape[1]}**</span> variables
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            st.markdown('###  <span style="color:#527EDB">2- Séparation du jeu de données - Encodage de la variable cible </span>', unsafe_allow_html=True)

            texte = """
            Dans cette étape, nous avons procédé comme suit :
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            texte = """
            ##### &#10148; <span style="color:orange">**Séparation**</span> de la variable <span style="color:orange">**cible**</span> \
            des variables <span style="color:orange">**explicatives**</span> :  
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            # show_checkbox = st.checkbox("a)- Séparation de la variable cible « deposit » des variables explicatives")
            # if show_checkbox:
            code = """
            # Séparation features et target
            features = df.drop('deposit',axis=1) 
            target = df['deposit']
            """
            st.code(code, language='python')

            X_test_shape = X_test.shape
            data = {
            'Data': ['features', 'target'],
            'Dimensions': [f"{len(df_mod)} lignes x {df_mod.shape[1]-1} colonnes",
                            f"{len(df_mod)} lignes x 1 colonne"]
            }
            data = pd.DataFrame(data)
            st.dataframe(data, hide_index=True)
            
            texte = """
            ##### &#10148; <span style="color:orange">**Encodage**</span> de la variable <span style="color:orange">**cible**</span> \
            en valeurs <span style="color:orange">**binaires [0, 1]**</span> au lieu de [no, yes] :  
            """
            st.markdown(texte, unsafe_allow_html=True)

            # show_checkbox = st.checkbox("b)- Encodage de la variable cible en valeurs binaires (0, 1) au lieu de (no, yes)")
            # if show_checkbox:
            code = """
            # Encodage de la variable cible
            target = df['deposit'].map({'yes': 1, 'no': 0})
            """
            st.code(code, language='python')
            
            texte = """
            ##### &#10148; <span style="color:orange">**Séparation**</span> du jeu de données en <span style="color:orange">**Train & Test**</span> \
            (<span style="color:orange">**20%**</span> de Test) :  
            """
            st.markdown(texte, unsafe_allow_html=True)

            # show_checkbox = st.checkbox("c)- Séparation du jeu de données en Train & Test (20% de Test size)")
            # if show_checkbox:
            code = """
            # Train test split
            X_train, X_test, y_train, y_test = train_test_split(data, target, test_size=0.2, random_state=48)
            """
            st.code(code, language='python')

            X_test_shape = X_test.shape
            data = {
            'Data': ['X_train', 'X_test'],
            'Dimensions': [f"{len(df_mod)-X_test_shape[0]} lignes x {X_test_shape[1]} colonnes",
                            f"{X_test_shape[0]} lignes x {X_test_shape[1]} colonnes"]
            }
            data = pd.DataFrame(data)
            st.dataframe(data, hide_index=True)
            
            texte = """
            ##### &#10148; <span style="color:orange">**Distinction**</span> des features en variables <span style="color:orange">**numériques**</span> \
            et <span style="color:orange">**catégorielles**</span> :  
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            # show_checkbox = st.checkbox("d)- Distinction des features en variables numériques et variables catégorielles")
            # if show_checkbox:
            code = """
            # Définition des transformers pour le preprocessing
            numeric_features = data.select_dtypes(include=["int64", "float64"]).columns.tolist()
            categorical_features = data.select_dtypes(include=["object", "string", "category"]).columns.tolist()
            """
            st.code(code, language='python')

            numeric_features = X_test.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
            categorical_features = X_test.select_dtypes(include=["object", "string", "category"]).columns.tolist()
            data = {
            'Data': ['numeric_features', 'categorical_features'],
            'Count': [len(numeric_features),len(categorical_features)]
            }
            data = pd.DataFrame(data)
            st.dataframe(data, hide_index=True)
            
            st.markdown('###  <span style="color:#527EDB">3- Encodage - Standardisation features</span>', unsafe_allow_html=True)
            
            texte = """
            ##### &#10148; <span style="color:orange">**Encodage**</span> des variables <span style="color:orange">**catégorielles**</span> 
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            texte = f"""
            Comme vu précedemment, nous disposons de {len(categorical_features)} features catégorielles. \n
            Celles-ci ne peuvent pas être directement traitées par les algorithmes de machine learning. \n
            Nous allons donc les encoder en utilisant la méthode <span style="color:orange">**OneHotEncoder**</span>
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            texte = """
            ##### &#10148; <span style="color:orange">**Standardisation**</span> des variables <span style="color:orange">**numériques**</span> 
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            texte = f"""
            Après l'étape d'encodage des variables catégorielles, nos données sont maintenant tous <span style="color:orange">**numériques**</span>. \n
            Elles contiennent des <span style="color:orange">**outliers**</span> mais surtout à des échelles <span style="color:orange">**différentes**</span>. \n
            Cependant, certaines algorithmes de machine learning sont <span style="color:orange">**sensibles**</span> à l'échelle des données. \n
            Pour notre cas, nous allons utiliser la méthode <span style="color:orange">**StandardScaler**</span>
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            texte = """
            ##### &#10148; <span style="color:orange">**Pipeline**</span> de traitement
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            # show_checkbox = st.checkbox("e)- Pipeline d'encodage des features (OneHotEncoder pour categorical_features) \
            #                             et standasdisation via StandarScaler des numeric_features")
            # if show_checkbox:
            code = """
            categorical_transformer = OneHotEncoder()
            numeric_transformer = StandardScaler()

            preprocessor = ColumnTransformer(
                transformers=[
                    ("cat", categorical_transformer, categorical_features),
                    ("num", numeric_transformer, numeric_features)                        
                ]
            )
            """
            st.code(code, language='python')
            
            texte = """
            ##### &#10148; <span style="color:orange">**Aperçu**</span> de <span style="color:orange">**X_test**</span> 
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            st.dataframe(sampling(X_test_preprocessed, 5), hide_index=True)

             
        with tabs2[1]:
            
            # if active_index == 1:
            st.markdown('## <span style="color:#FF7900">VII- Initialisation des modèles</span>', unsafe_allow_html=True)
            st.markdown('###  <span style="color:#527EDB">A- Choix des tests</span>', unsafe_allow_html=True)

            texte = """
            Pour le choix de notre modèle de machine learning, nous sommes partis sur le test de 7 modèles : \n
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            # show_checkbox = st.checkbox("Pipeline d'initialisation des modèles")
            # if show_checkbox:
            code = """
            # Définition des modèles
            models = {
                "Régression Logistique": LogisticRegression(random_state=0),
                "Decision Tree": DecisionTreeClassifier(random_state=0),
                "Random Forest": RandomForestClassifier(random_state=0),
                "SVM": SVC(random_state=0),
                "KNN": KNeighborsClassifier(),
                "GBC": GradientBoostingClassifier(random_state=0),
                "ABC": AdaBoostClassifier(random_state=0)
            }
            """
            st.code(code, language='python')
            
            st.markdown('####  <span style="color:#527EDB">B- Choix de la métrique</span>', unsafe_allow_html=True)

            texte = """
            D’un point de vue <span style="color:orange">stratégique</span>, nous allons partir sur le modèle qui permettra à cette banque 
            de <span style="color:orange">maximiser les souscriptions</span> à l’offre dépôt à terme. 
            \n Notre modèle devra lui permettre de cibler dans ces futures campagnes marketing <span style="color:orange">uniquement les vrais clients</span> potentiels. 
            \n Ainsi, nous avons fait le choix de <span style="color:orange">maximiser les vrais positifs</span> et par conséquent nous avons opté dans un premier temps
            sur les modèles ayant le <span style="color:orange">meilleur score Recall</span>
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            st.markdown('####  <span style="color:#527EDB">C- Evaluation des modèles :</span>', unsafe_allow_html=True)

            texte = """
            Ci-dessous le résultat de l'évaluation des modèles cités précédemment : 
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            # Importer une image
            chemin_image = "./ressources/img/Evaluation modèles Basiques.png"
            st.image(chemin_image, caption='Résultat des modèles', width=700)
            
            texte = """
            Pour la suite de la modélisation, nous allons retenir les 3 modèles (<span style="color:orange">Random Forest, SVM et GBC</span>)
            qui ont les meilleurs scores en Recall et mettre en place un processus d'<span style="color:orange">optimisation des paramètres</span>
            """
            st.markdown(texte, unsafe_allow_html=True)
        
        with tabs2[2]:
            
            # if active_index == 2:
                
            st.markdown('## <span style="color:#FF7900">VIII- Modélisation avec optimisation des hyperparamètres</span>', unsafe_allow_html=True)
            
            texte = """
            L'étape qui précède cette partie est la recherche de <span style="color:orange">meilleures combinaisons de paramètres</span> via
            <span style="color:orange">GridSearchCV</span> qui optimisent la métrique <span style="color:orange">Recall</span>. \n
            Cela afin d\'<span style="color:orange">analyser</span> et <span style="color:orange">comparer</span> les résultats et finalement pouvoir <span style="color:orange">retenir le meileur modèle</span> capable de répondre à note problèmatique.
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            st.markdown('### <span style="color:#FF7900"> ➔ Modélisation en live</span>', unsafe_allow_html=True)
            
            option = st.selectbox(
                "**Model Selection**",
                ["Support Vector Machine (Predict Proba)", "Random Forest Classifier" ,"Gradient Boosting Classifier"], key='model_selectbox')
            
            option_metric = st.selectbox(
                "**Metric Selection**",
                [  "Training Recall classe 1", "Test Recall classe 1", "Diff Train & Test Recall",
                   "Best parameters","Training Accuracy", "Test Accuracy",
                   "Training Precision Classe 1", "Test Precision Classe 1",
                   "Training F1 classe 1", "Test F1 classe 1"], key='Metric_selectbox')
            
            # Display the corresponding dataframe based on the selection
            if option == "Random Forest Classifier" :
                
                st.session_state.active_tab = 2
                
                if option_metric == "Best parameters" : 
                    
                    st.session_state.active_tab = 2
                    best_params = model_rf.get_params()
                    
                    best_params_list = ""
                    for key, value in best_params.items():
                        best_params_list += f"<li style='list-style-type: none;'>➔ {key} : <span style=\"color:orange\">{value}</span></li>"
                        
                    st.markdown(f"""####  <span style="color:#527EDB">Les <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> sont : 
                                """, unsafe_allow_html=True)    

                    st.markdown(f"<ul>{best_params_list}</ul>", unsafe_allow_html=True)
                
                if option_metric == "Training Accuracy" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_accuracy = round(accuracy_score(y_true=y_train_np, y_pred=model_rf.predict(X_train_np))*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {train_accuracy}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Test Accuracy" : 
                    
                    st.session_state.active_tab = 2
                    
                    test_accuracy = round(accuracy_score(y_true=y_test_np, y_pred=model_rf.predict(X_test_np))*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {test_accuracy}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Training Precision Classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_precision_1 = round(precision_score(y_true=y_train_np, y_pred=model_rf.predict(X_train_np), pos_label=1)*100, 4)
                    
                    st.markdown(f""""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {train_precision_1}%
                                """, unsafe_allow_html=True)
                    
                if option_metric == "Test Precision Classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    test_precision_1 = round(precision_score(y_true=y_test_np, y_pred=model_rf.predict(X_test_np), pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {test_precision_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Training Recall classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_recall_1 = round(recall_score(y_true=y_train_np, y_pred=model_rf.predict(X_train_np), pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {train_recall_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Test Recall classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    test_recall_1 = round(recall_score(y_true=y_test_np, y_pred=model_rf.predict(X_test_np), pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {test_recall_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Diff Train & Test Recall" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_recall_1 = round(recall_score(y_true=y_train_np, y_pred=model_rf.predict(X_train_np), pos_label=1)*100, 4)
                    test_recall_1 = round(recall_score(y_true=y_test_np, y_pred=model_rf.predict(X_test_np), pos_label=1)*100, 4)
                    rate_fit = ((train_recall_1 - test_recall_1)).round(4)
                    
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {rate_fit}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Training F1 classe 1" :
                     
                    st.session_state.active_tab = 2
                    
                    train_f1_1 = round(f1_score(y_true=y_train_np, y_pred=model_rf.predict(X_train_np), pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {train_f1_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Test F1 classe 1" : 
                    
                    st.session_state.active_tab = 2
                    test_f1_1 = round(f1_score(y_true=y_test_np, y_pred=model_rf.predict(X_test_np), pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {test_f1_1}
                                """, unsafe_allow_html=True)
                    
            elif option == "Support Vector Machine" :
                
                st.session_state.active_tab = 2
                
                if option_metric == "Best parameters" : 
                    
                    st.session_state.active_tab = 2
                    best_params = model_svm.get_params()
                    
                    best_params_list = ""
                    for key, value in best_params.items():
                        best_params_list += f"<li style='list-style-type: none;'>➔ {key} : <span style=\"color:orange\">{value}</span></li>"
                        
                    st.markdown(f"""####  <span style="color:#527EDB">Les <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> sont : 
                                """, unsafe_allow_html=True)    

                    st.markdown(f"<ul>{best_params_list}</ul>", unsafe_allow_html=True)
                
                if option_metric == "Training Accuracy" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_accuracy = round(accuracy_score(y_true=y_train_np, y_pred=model_svm.predict(X_train_np))*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {train_accuracy}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Test Accuracy" : 
                    
                    st.session_state.active_tab = 2
                    
                    test_accuracy = round(accuracy_score(y_true=y_test_np, y_pred=model_svm.predict(X_test_np))*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {test_accuracy}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Training Precision Classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_precision_1 = round(precision_score(y_true=y_train_np, y_pred=model_svm.predict(X_train_np), pos_label=1)*100, 4)
                    
                    st.markdown(f""""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {train_precision_1}%
                                """, unsafe_allow_html=True)
                    
                if option_metric == "Test Precision Classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    test_precision_1 = round(precision_score(y_true=y_test_np, y_pred=model_svm.predict(X_test_np), pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {test_precision_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Training Recall classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_recall_1 = round(recall_score(y_true=y_train_np, y_pred=model_svm.predict(X_train_np), pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {train_recall_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Test Recall classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    test_recall_1 = round(recall_score(y_true=y_test_np, y_pred=model_svm.predict(X_test_np), pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {test_recall_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Diff Train & Test Recall" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_recall_1 = round(recall_score(y_true=y_train_np, y_pred=model_svm.predict(X_train_np), pos_label=1)*100, 4)
                    test_recall_1 = round(recall_score(y_true=y_test_np, y_pred=model_svm.predict(X_test_np), pos_label=1)*100, 4)
                    rate_fit = ((train_recall_1 - test_recall_1)).round(4)
                    
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {rate_fit}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Training F1 classe 1" :
                     
                    st.session_state.active_tab = 2
                    
                    train_f1_1 = round(f1_score(y_true=y_train_np, y_pred=model_svm.predict(X_train_np), pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {train_f1_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Test F1 classe 1" : 
                    
                    st.session_state.active_tab = 2
                    test_f1_1 = round(f1_score(y_true=y_test_np, y_pred=model_svm.predict(X_test_np), pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {test_f1_1}%
                                """, unsafe_allow_html=True)
                    
            elif option == "Gradient Boosting Classifier" :
                
                st.session_state.active_tab = 2
                
                if option_metric == "Best parameters" : 
                    
                    st.session_state.active_tab = 2
                    best_params = model_gbc.get_params()
                    
                    best_params_list = ""
                    for key, value in best_params.items():
                        best_params_list += f"<li style='list-style-type: none;'>➔ {key} : <span style=\"color:orange\">{value}</span></li>"
                        
                    st.markdown(f"""####  <span style="color:#527EDB">Les <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : 
                                """, unsafe_allow_html=True)    

                    st.markdown(f"<ul>{best_params_list}</ul>", unsafe_allow_html=True)
                
                if option_metric == "Training Accuracy" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_accuracy = round(accuracy_score(y_true=y_train_np, y_pred=model_gbc.predict(X_train_np))*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {train_accuracy}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Test Accuracy" : 
                    
                    st.session_state.active_tab = 2
                    
                    test_accuracy = round(accuracy_score(y_true=y_test_np, y_pred=model_gbc.predict(X_test_np))*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {test_accuracy}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Training Precision Classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_precision_1 = round(precision_score(y_true=y_train_np, y_pred=model_gbc.predict(X_train_np), pos_label=1)*100, 4)
                    
                    st.markdown(f""""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {train_precision_1}%
                                """, unsafe_allow_html=True)
                    
                if option_metric == "Test Precision Classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    test_precision_1 = round(precision_score(y_true=y_test_np, y_pred=model_gbc.predict(X_test_np), pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {test_precision_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Training Recall classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_recall_1 = round(recall_score(y_true=y_train_np, y_pred=model_gbc.predict(X_train_np), pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {train_recall_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Test Recall classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    test_recall_1 = round(recall_score(y_true=y_test_np, y_pred=model_gbc.predict(X_test_np), pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {test_recall_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Diff Train & Test Recall" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_recall_1 = round(recall_score(y_true=y_train_np, y_pred=model_gbc.predict(X_train_np), pos_label=1)*100, 4)
                    test_recall_1 = round(recall_score(y_true=y_test_np, y_pred=model_gbc.predict(X_test_np), pos_label=1)*100, 4)
                    rate_fit = ((train_recall_1 - test_recall_1)).round(4)
                    
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {rate_fit}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Training F1 classe 1" :
                     
                    st.session_state.active_tab = 2
                    
                    train_f1_1 = round(f1_score(y_true=y_train_np, y_pred=model_gbc.predict(X_train_np), pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {train_f1_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Test F1 classe 1" : 
                    
                    st.session_state.active_tab = 2
                    test_f1_1 = round(f1_score(y_true=y_test_np, y_pred=model_gbc.predict(X_test_np), pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {test_f1_1}%
                                """, unsafe_allow_html=True)
                
                
            elif option == "Support Vector Machine (Predict Proba)":
                
                st.session_state.active_tab = 2
                
                # seuil = st.slider("Seuil de probabilité", value=50)
                seuil = st.number_input("Seuil de probabilité", value=50)
                # st.write("Seuil de probabilité à prendre: ",seuil)
                
                st.session_state.active_tab = 2
                
                y_prob = model_svm_predict_proba.predict_proba(X_test_np)[:, 1]
                y_train_pred = model_svm_predict_proba.predict(X_train_np)
                
                # Prédictions avec un seuil personnalisé
                y_pred = (y_prob >= (seuil/100)).astype(int)
                
                if option_metric == "Best parameters" : 
                    
                    st.session_state.active_tab = 2
                    best_params = model_svm_predict_proba.get_params()
                    
                    best_params_list = ""
                    for key, value in best_params.items():
                        best_params_list += f"<li style='list-style-type: none;'>➔ {key} : <span style=\"color:orange\">{value}</span></li>"
                        
                    st.markdown(f"""####  <span style="color:#527EDB">Les <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : 
                                """, unsafe_allow_html=True)    

                    st.markdown(f"<ul>{best_params_list}</ul>", unsafe_allow_html=True)
                
                if option_metric == "Training Accuracy" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_accuracy = round(accuracy_score(y_true=y_train_np, y_pred=y_train_pred)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {train_accuracy}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Test Accuracy" : 
                    
                    st.session_state.active_tab = 2
                    
                    test_accuracy = round(accuracy_score(y_true=y_test_np, y_pred=y_pred)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> est de : \n
                                ➔ {test_accuracy}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Training Precision Classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_precision_1 = round(precision_score(y_true=y_train_np, y_pred=y_train_pred, pos_label=1)*100, 4)
                    
                    st.markdown(f""""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {train_precision_1}%
                                """, unsafe_allow_html=True)
                    
                if option_metric == "Test Precision Classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    test_precision_1 = round(precision_score(y_true=y_test_np, y_pred=y_pred, pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {test_precision_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Training Recall classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_recall_1 = round(recall_score(y_true=y_train_np, y_pred=y_train_pred, pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {train_recall_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Test Recall classe 1" : 
                    
                    st.session_state.active_tab = 2
                    
                    test_recall_1 = round(recall_score(y_true=y_test_np, y_pred=y_pred, pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {test_recall_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Diff Train & Test Recall" : 
                    
                    st.session_state.active_tab = 2
                    
                    train_recall_1 = round(recall_score(y_true=y_train_np, y_pred=y_train_pred, pos_label=1)*100, 4)
                    test_recall_1 = round(recall_score(y_true=y_test_np, y_pred=y_pred, pos_label=1)*100, 4)
                    rate_fit = ((train_recall_1 - test_recall_1)).round(4)
                    
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {rate_fit}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Training F1 classe 1" :
                     
                    st.session_state.active_tab = 2
                    
                    train_f1_1 = round(f1_score(y_true=y_train_np, y_pred=y_train_pred, pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {train_f1_1}%
                                """, unsafe_allow_html=True)
                
                if option_metric == "Test F1 classe 1" : 
                    
                    st.session_state.active_tab = 2
                    test_f1_1 = round(f1_score(y_true=y_test_np, y_pred=y_pred, pos_label=1)*100, 4)
                    
                    st.markdown(f"""####  <span style="color:#527EDB">Le <span style="color:orange">{option_metric}</span> sur le \
                                modèle <span style="color:orange">{option}</span> : \n
                                ➔ {test_f1_1}%
                                """, unsafe_allow_html=True)
                    
                st.markdown('#### <span style="color:#FF7900"> ➔ Ajustement du seuil de probabilité</span>', unsafe_allow_html=True)
                texte = """
                Vu l'overfiiting élevé sur le modèle SVM avec le Best Estimator, une autre solution est d'utiliser la méthode <span style="color:orange">**predict_proba**</span>
                afin de pouvoir jouer sur un  <span style="color:orange">**seuil**</span> de tolérance pouvant maximiser notre métrique Recall et réduire l'overfitting.
                """
                st.markdown(texte, unsafe_allow_html=True)

                texte = """
                En le fixant à <span style="color:orange">**40%**</span>, on aura <span style="color:orange">**réduit**</span> l'overfitting à <span style="color:orange">**5.98%**</span>.
                """
                st.markdown(texte, unsafe_allow_html=True)

            
                    
        with tabs2[3]:
            
            # if active_index == 3:
            st.markdown('## <span style="color:#FF7900">IX- Synthèse des modèles</span>', unsafe_allow_html=True)
            
            texte = """
            L'objectif de ce chapitre est de pouvoir comparer le résutat des modèles après les recherches des hyperparamètres qui maximisent le métrique "**Recall**" \n
            Pour chaque modèle, nous allons  nous concentrer sur les métriques <span style="color:#67c8f7">**Training Recall classe 1**</span>, 
            <span style="color:#fb2e01">**Test Recall classe 1**</span> et <span style="color:LawnGreen">**Diff Rate Fit Recall**</span>
            que l'on considère comme indicateur d'<span style="color:LawnGreen">***overfitting***</span>. \n
            """
            st.markdown(texte, unsafe_allow_html=True)
            
            st.markdown('###  <span style="color:#527EDB">A- Tableau de synthèse', unsafe_allow_html=True)
            
            synthese_model_no_params = synthese_model.loc[synthese_model['Model'] != 'Best Parameters']
            
            df_copy = synthese_model_no_params.copy()
            df_copy.loc[:, df_copy.columns != "Model"] = (df_copy.loc[:, df_copy.columns != "Model"].astype(float).round(2)).astype(str) + '%'
            
            # Coloration
            row_to_color1 = 'Training Recall classe 1'
            row_to_color2 = 'Test Recall classe 1'
            row_to_color3 = 'Diff Rate Fit Recall'

            # Appliquer le style au DataFrame
            styled_train2 = df_copy.style.apply(highlight_rows, axis=None, row_value1=row_to_color1, row_value2=row_to_color2, row_value3=row_to_color3)
            st.write(styled_train2.to_html(escape=False), unsafe_allow_html=True)
            
            st.markdown('###  <span style="color:#527EDB">B- Graphique de comparaison', unsafe_allow_html=True)
            
            columns_to_filter = ['Training Recall classe 1', 'Test Recall classe 1']
            
            df_train_recall = filter_col_reshape(df_copy,columns_to_filter)
            
            training_kpi, test_kpi = ("Training Recall classe 1", "Test Recall classe 1")
            
            compare_train_test(df_train_recall, 
                   title="", 
                   training_kpi=training_kpi, 
                   test_kpi=test_kpi)
            
            st.markdown('###  <span style="color:#527EDB">C- Choix du meilleur modèle', unsafe_allow_html=True)
            
            
            image_path = "ressources/img/image_plus.png"

            ### Tableau
            def display_model_info_table():
                # Define model information with embedded HTML for images
                model_info = [
                    {
                        "Model": "Support Vector Machine",
                        "Le plus": "<span style='color: LawnGreen;'>➔ Ce modèle a le meilleur score recall sur TrainSet. <br>➔ Il se retrouve en 2ème position sur le score recall TestSet.</span>",
                        "Le moins": "<span style='color: #FF6347;'>➔ Il a le maximum d'overfitting (> 10%). <br>➔ Son temps d'entrainement est assez lent.</span>"
                    },
                    {
                        "Model": "Support Vector Machine (Predict Proba)",
                        "Le plus": "<span style='color: LawnGreen;'>➔ Ce modèle a le meilleur score recall sur TrainSet. <br>➔ Mais surtout il a le meilleur score sur le TestSet. <br>➔ Enfin le meilleur en terme d'overfitting.</span>",
                        "Le moins": "<span style='color: #FF6347;'>➔ Son élaboration présente un risque pour l'entreprise car prend un seuil d'acceptation assez bas (40%). <br>➔ Son temps d'entrainement est assez lent.</span>"
                    },
                    {
                        "Model": "Random Forest Classifier",
                        "Le plus": "<span style='color: LawnGreen;'>➔ L'overfiitng sur ce modèle est acceptable (< 10%). <br>➔ Ce modèle est un modèle réputé stable.</span>",
                        "Le moins": "<span style='color: #FF6347;'>➔ Ce modèle se trouve en 3ème position en terme de recall score sur TrainSet. <br>➔ idem sur le TestSet.</span>"
                    },
                    {
                        "Model": "Gradient Boosting Classifier",
                        "Le plus": "<span style='color: LawnGreen;'>➔ Ce modèle a un overfitting acceptable (< 10%). <br>➔ Ce modèle est un modèle réputé stable.</span>",
                        "Le moins":"<span style='color: #FF6347;'>➔ Ce modèle a le moins de score recall sur TrainSet vs les autres modèles. <br>➔ idem sur le TestSet.</span>"
                    }
                ]

                # Create a DataFrame for table
                df = pd.DataFrame(model_info)
                
                # Display the table with HTML formatting
                st.markdown(df.to_html(escape=False, index=False), unsafe_allow_html=True)

            display_model_info_table()
            
            
            st.markdown('#### <span style="color:#FF7900">2- Choix final</span>', unsafe_allow_html=True)
            
            texte = """
            Suite à ces constats, 2 modèles sortent du lot : \n

            ➔ Si l'on considère le modèle <span style="color:#67c8f7">**SVM avec predict proba**</span>, 
            un retour à l'entreprise est nécessaire afin d'avoir l'approbation ou non du seuil de 40%
            tout en sachant le temps d'entrainement élevé du modèle. \n

            ➔ Le modèle <span style="color:#67c8f7">**Random Forest Classifier**</span> est aussi efficace
            avec des scores Train-Test Recall assez élevé, un overfitting acceptable et pour le coup un temps 
            de traitement normal. \n

            Pour la suite, nous allons rester sur ce dernier modèle pour réaliser les analyses d'interpretabilité et les perspectives. \n
            """
            st.markdown(texte, unsafe_allow_html=True)            

    if page == pages[3] : 
        tab_3 = ["**INTERPRETATION**", "**CONCLUSION & PRESPECTIVES**"]
        
        css_tab_content = load_css(css_tab_file_path)
        st.markdown(f"<style>{css_tab_content}</style>", unsafe_allow_html=True)

        tabs3 = st.tabs(tab_3)

        with tabs3[0]:
            st.markdown('## <span style="color:#FF7900">X- Interprétation du Modèle choisi</span>', unsafe_allow_html=True)

            texte = """
            Afin de garantir que les performances de notre modèle ne diminuent pas suite à des 
            changements probables de la distribution des variables explicatives, 
            il est indispensable de comprendre ce qui pousse notre modèle à prendre certaines décisions. \n 
            Donc, il faudra identifier les variables explicatives auxquelles notre modèle serait très sensible 
            et dont il faudra surveiller la distribution au fil du temps.\n
            Pour notre cas, nous allons utiliser la librairie SHAP pour réaliser ces analyses d'interpretabilité. \n
            """
            st.markdown(texte, unsafe_allow_html=True) 

            st.markdown('### <span style="color:#527EDB">A- Mise en place de l\'explainer SHAP</span>', unsafe_allow_html=True)

            texte = """
            En considérant le modèle <span style="color:orange">Random Forest Classifier</span> comme étant le <span style="color:orange">**best model**</span>, 
            l'étape suivante consiste à calculer les <span style="color:orange">**shap_values**</span> sur le jeu Test. \n
            Ceux-ci sont considérés comme la mesure d'<span style="color:orange">**impact**</span> de chaque variable dans le modèle.
            Ils sont calculés de la manière suivante : \n
            """
            st.markdown(texte, unsafe_allow_html=True) 

            code = """
            # Interpretation SHAP
            explainer = shap.TreeExplainer(best_model)
            shap_values = explainer.shap_values(X_test_ppd)

            # Sélections des valeurs SHAP pour chaque classe
            shap_values_class_1 = shap_values[:, :, 1]
            shap_values_class_0 = shap_values[:, :, 0]
            """
            
            st.code(code, language='python')

            st.markdown('### <span style="color:#527EDB">B- Features importances</span>', unsafe_allow_html=True)

            texte = """
            Le graphique suivant montre l'importance de chaque variable dans le modèle : \n
            """
            st.markdown(texte, unsafe_allow_html=True) 

            st.image("ressources/img/Features_importances.png")

            texte = """
            ➔ Le plot ci-dessus nous a permis de conclure que de toutes les variables explicatives, 
            notre modèle est plutôt <span style="color:orange">plus sensible</span> à la variable 
            <span style="color:orange">« duration »</span> et à des <span style="color:orange">proportions dominantes</span>. \n 
            ➔ Cependant, cette variable ne fait pas partie de celles dont nous connaissons en <span style="color:orange">amont</span> les valeurs. \n
            Ce qui constitue un <span style="color:orange">frein à l’efficacité</span> de notre modèle. \n
            ➔ L’influence dominante de la variable « duration » sur notre modèle laissent supposer aussi 
            que les <span style="color:orange">autres variables</span> ont une <span style="color:orange">faible influence</span> sur notre modèle. \n
            ➔ Pour confirmer cette hypothèse, nous allons <span style="color:orange">re-tester</span> notre modèle sur le même jeu de données
            mais <span style="color:orange">sans</span> cette variable « duration » (cf. partie D-). \n
            """
            st.markdown(texte, unsafe_allow_html=True) 

            st.markdown('### <span style="color:#527EDB">C- Features values vs Shap values</span>', unsafe_allow_html=True)

            texte = """
            ➔ Le plot suivant nous permettra de voir à quel point, une valeur <span style="color:orange">(élevée ou faible)</span>
            d'une feature impactera <span style="color:orange">(positivement ou négativement)</span> notre modèle."""
            st.markdown(texte, unsafe_allow_html=True)

            st.image("ressources/img/summary_plot_shap.png")
        
            st.markdown('### <span style="color:#527EDB">D- Résultat du modèle sans la variable « duration »</span>', unsafe_allow_html=True)

            texte = """
            Nous avons utilisé notre jeu de données sans la variable « duration », réalisé un GridSearchCV et obtenu le résultat suivant :"""
            st.markdown(texte, unsafe_allow_html=True)

            # Extraction et affichage des paramètres
            df_rf_sans_dur.columns = ['Metrics', 'Values']
            best_params_str = df_rf_sans_dur.loc[df_rf_sans_dur['Metrics'] == 'Best Parameters', 'Values'].values[0]
            best_params = eval(best_params_str)  # Convert the string representation of the dictionary back to a dictionary

            st.markdown('<span style="color:#527EDB; font-weight: bold;">➔ Best Parameters :</span>', unsafe_allow_html=True)
            
            best_params_list = ""
            for key, value in best_params.items():
                best_params_list += f"<li style='list-style-type: none;'>➔ {key} : <span style=\"color:orange\">{value}</span></li>"

            st.markdown(f"<ul>{best_params_list}</ul>", unsafe_allow_html=True)

            # Affichage des valeurs pour "Résultat en Recall"
            st.markdown('<span style="color:#527EDB; font-weight: bold;">➔ Résultat en Recall:</span>', unsafe_allow_html=True)

            # Récupération des valeurs spécifiques depuis le DataFrame
            training_recall_classe_1 = round(float(df_rf_sans_dur.loc[df_rf_sans_dur['Metrics'] == 'Training Recall classe 1', 'Values'].values[0]),2)
            test_recall_classe_1 = round(float(df_rf_sans_dur.loc[df_rf_sans_dur['Metrics'] == 'Test Recall classe 1', 'Values'].values[0]),2)
            diff_rate_fit_recall = round(float(df_rf_sans_dur.loc[df_rf_sans_dur['Metrics'] == 'Diff Rate Fit Recall', 'Values'].values[0]),2)

            # Construction de la liste HTML sans puces
            recall_list = ""
            recall_list += f"<li style='list-style-type: none;'>➔ Training Recall Classe 1 : <span style=\"color:orange\">{training_recall_classe_1}%</span></li>"
            recall_list += f"<li style='list-style-type: none;'>➔ Test Recall Classe 1 : <span style=\"color:orange\">{test_recall_classe_1}%</span></li>"
            recall_list += f"<li style='list-style-type: none;'>➔ Différence entre Train et Test Fit Recall : <span style=\"color:orange\">{diff_rate_fit_recall}%</span></li>"
            recall_list += f"<li style='list-style-type: none;'>➔ Ce qui nous amène à conclure qu'on aura <span style=\"color:orange\">pas de résultat exploitable</span> sans la variable « duration »</span></li>"

            st.markdown(f"<ul>{recall_list}</ul>", unsafe_allow_html=True)
            
            # Affichage des valeurs pour "Résultat en Recall"
            st.markdown('<span style="color:#527EDB; font-weight: bold;">➔ Autres métriques:</span>', unsafe_allow_html=True)
            kpi_list = ['Training Accuracy', 'Test Accuracy', 'Training Precision Classe 1',
                        'Test Precision Classe 1', 'Training F1 classe 1', 'Test F1 classe 1' ]
            df_rf_other_sans_dur = df_rf_sans_dur[df_rf_sans_dur['Metrics'].isin(kpi_list)]
            df_rf_other_sans_dur.loc[:,'Values'] = (df_rf_other_sans_dur['Values'].astype(float).round(2)).astype(str) + '%'
            
            # st.dataframe(df_rf_other.astype(str), hide_index=True)
            st.write(df_rf_other_sans_dur.to_html(index=False, escape=False), unsafe_allow_html=True)

            
        
        with tabs3[1]:
            st.markdown('## <span style="color:#FF7900">XI- CONCLUSION & PERSPECTIVES</span>', unsafe_allow_html=True)

            st.markdown('### <span style="color:#527EDB">A- Conclusion</span>', unsafe_allow_html=True)

            texte = """
            A travers l’approche <span style="color:orange">quantitative</span>, nous avons constaté que la 
            <span style="color:orange">durée de communication</span> alloué à chaque prospect 
            durant les <span style="color:orange">campagnes marketing</span>  <span style="color:orange">influence</span>
            de façon très <span style="color:orange">significative la <span style="color:orange">décision</span> 
            de souscrire ou non à l’offre « Dépôt à terme ». \n  
            Cependant, cette variable ne pourra être déterminée en <span style="color:orange">amont</span>
            pour pouvoir <span style="color:orange">garantir la fiabilité</span> de notre modèle. \n 
            ➔ C’est pourquoi nous <span style="color:orange">recommandons</span> à la banque de <span style="color:orange">fixer la durée</span>
            de communication à des intervalles <span style="color:orange">spécifiques</span>.  \n 
            """
            st.markdown(texte, unsafe_allow_html=True) 

            texte = """
            Si l'on rappelle la distribution de cette variable :  \n 
            """
            st.markdown(texte, unsafe_allow_html=True)
            col_name = "duration_class" 
            visual_hist_st_px(df_viz,  col_name, var_cible)

            texte = """
            ➔ Cela révèle qu’un prospect a plus de chance de souscrire à l'offre si la durée dépasse les <span style="color:orange">4 minutes</span>. 
            Ainsi, la banque pourra prendre cette valeur comme <span style="color:orange">seuil minimal</span> pour ces futures campagnes marketing.
            """
            st.markdown(texte, unsafe_allow_html=True)

            texte = """
            ➔ En complément, nous proposons à la banque de partir sur ce <span style="color:orange">profil type</span> 
            de client pour <span style="color:orange">augmenter ces chances</span> :
            """
            st.markdown(texte, unsafe_allow_html=True)
            st.image("ressources/img/Profil_type_conclusion.png")

            st.markdown('### <span style="color:#527EDB">B- Perspectives</span>', unsafe_allow_html=True)

            texte = """
            ➔ En termes de perspectives, nous pourrons proposer à la banque une nouvelle approche basée sur le 
            <span style="color:orange">clustering</span> 
            afin d’avoir une démarcation claire entre les clients ayant des caractéristiques similaires.
            """
            st.markdown(texte, unsafe_allow_html=True)

            texte = """
            ➔ D’un point de vue qualitatif, nous suggérons à la banque d’initier des <span style="color:orange">focus groupe</span>
            ou des <span style="color:orange">entretiens individuels</span>, permettant d’explorer les <span style="color:orange">motivations</span>,
            les <span style="color:orange">perceptions</span> et les <span style="color:orange">expériences</span> des individus. \n
            Cette approche complémentaire offre une perspective plus <span style="color:orange">riche</span> 
            et <span style="color:orange">contextuelle</span>, ce qui peut être essentiel pour prendre des <span style="color:orange">décisions plus éclairées</span>. 
            """
            st.markdown(texte, unsafe_allow_html=True)

            texte = """
            ➔ En <span style="color:orange">combinant les deux approches</span>, quantitative et qualitative,
            nous pouvons obtenir une vision plus <span style="color:orange">complète</span> et <span style="color:orange">nuancée</span>,
            <span style="color:orange">bénéfique</span> pour les <span style="color:orange">métiers</span>
            et la <span style="color:orange">prise de décision</span>. 
            """
            st.markdown(texte, unsafe_allow_html=True)

            texte = """
            ➔ Ci-après le résumé des possibilités offertes à l'entreprise pour <span style="color:orange">optimiser ses campagnes marketing</span> : 
            """
            st.markdown(texte, unsafe_allow_html=True)



            cols_conc = st.columns(4, gap="medium")

            with cols_conc[0]:
                st.image("ressources/img/ML Classification Binaire.png", use_column_width=True)
                texte = f"""
                ➔ Notre modèle Machine Learning de <span style="color:orange">classification</span> est prêt à être industrialisé.
                """
                st.markdown(texte, unsafe_allow_html=True)

            with cols_conc[1]:
                st.image("ressources/img/clustering_client.png", use_column_width=True)
                texte = """
                ➔ Possibilité de mettre en place un modèle ML de <span style="color:orange">clustering clients</span> 
                """
                st.markdown(texte, unsafe_allow_html=True)

            with cols_conc[2]:
                st.image("ressources/img/Entretien individuel.png", use_column_width=True)
                texte = """
                ➔ Possibilité de programmer des <span style="color:orange">entretiens individuels</span> avec les parties prenantes
                """
                st.markdown(texte, unsafe_allow_html=True)

            with cols_conc[3]:
                st.image("ressources/img/Focus group 2.png", use_column_width=True)
                texte = """
                ➔ Possibilité de programmer des <span style="color:orange">focus en groupe</span> avec les parties prenantes
                """
                st.markdown(texte, unsafe_allow_html=True)


if __name__ == '__main__':
    main()