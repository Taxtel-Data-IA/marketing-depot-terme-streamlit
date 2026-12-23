<div align="center">

# 🏦 Raconter un modèle de Machine Learning avec Streamlit

**Prédiction de souscription à un dépôt à terme : des résultats techniques expliqués à un public non technique**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35.0-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.2-F7931E?logo=scikitlearn&logoColor=white)

</div>

> 🔗 **La modélisation est publiée dans un dépôt dédié : [marketing-depot-terme](https://github.com/Taxtel-Data-IA/marketing-depot-terme)** (notebook, fonctions et rapport). Le présent dépôt porte sur la **restitution** des résultats.

<div align="center">

### 🎬 Sans rien installer, découvrez le modèle en action sur le site ci-dessous $\color{#FF4B4B}{\small\swarrow}$

<p>
  <a href="https://marketing-depot-terme-app-taxtel-liora-promo-2023.streamlit.app/">
    <img src="https://img.shields.io/badge/%F0%9F%9A%80_Lancer_l'application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Lancer l'application">
  </a>
</p>

<p>
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=22&pause=1000&color=FF4B4B&center=true&vCenter=true&width=600&lines=Quels+clients+contacter+en+priorit%C3%A9+%3F;Du+mod%C3%A8le+%C3%A0+la+d%C3%A9cision+m%C3%A9tier;Testez+l'application+en+ligne+!" alt="Quels clients contacter en priorité ?">
</p>

</div>

## 💡 Pourquoi ce projet
Un bon modèle ne suffit pas à réussir un projet de Machine Learning. Les décideurs doivent aussi comprendre ce qu’il apporte, sur quoi il s’appuie et quelles sont ses limites. Cette application met en avant le **data storytelling** : passer des données et des métriques à un récit qui aide à décider.

## 🎯 La question métier
Quels clients une banque doit-elle contacter en priorité pour leur proposer un **dépôt à terme** ?

## 🧭 Le parcours de l’application

| Étape | Page | La question posée |
|---|---|---|
| 1 | Introduction & Dataset | Quel est l’enjeu et de quelles données dispose-t-on ? |
| 2 | Data Quality & Exploratory Analysis | Les données sont-elles fiables et que nous apprennent-elles ? |
| 3 | Preprocessing & Modelization | Quel modèle repère le mieux les souscripteurs ? |
| 4 | Interpretation & Perspectives | Pourquoi ces prédictions et que faire ensuite ? |

## 🗣 De la technique au métier

| Résultat technique (Random Forest, jeu de test) | Ce que cela signifie |
|---|---|
| Recall : 86,4 % | Sur 100 clients qui souscrivent, le modèle en repère environ 86 |
| Precision : 80,1 % | Sur 100 clients désignés par le modèle, environ 80 souscrivent |
| Recall sans `duration` : 56,9 % | Avant l’appel, le modèle ne repère qu’environ 57 souscripteurs sur 100 |

⚠️ **À retenir :** la durée d’un appel (`duration`) n’est connue qu’après l’appel. Les deux premiers chiffres l’utilisent et ne mesurent donc pas la capacité à cibler les clients en amont.

## 🚀 Lancer l’application
```bash
git clone https://github.com/Taxtel-Data-IA/marketing-depot-terme-streamlit.git
cd marketing-depot-terme-streamlit
python3.11 -m venv .venv          # ou : uv venv --seed --python 3.11 .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_projet_marketing.py
```

## 🗂 Arborescence
```
📦 marketing-depot-terme-streamlit
├── 🐍 streamlit_projet_marketing.py   # application
├── 📂 Sources/
│   ├── 📂 functions/                  # fonctions de traitement et d’affichage
│   ├── 📂 fichier/                    # données, modèles et métriques
│   └── 📂 Style/                      # feuille de style
├── 📂 ressources/                     # images et drapeaux
├── 📂 .streamlit/                     # thème de l’application
├── 📄 requirements.txt
├── 🚫 .gitignore
└── 📘 README.md
```

## 👥 Team Projet Marketing
Projet réalisé dans le cadre de la formation Data Analyst (promotion d’octobre 2023) par une équipe internationale :

- 🤝 4 collègues (Maroc 🇲🇦, Cameroun 🇨🇲 et Guinée Conakry 🇬🇳)
- 👤 [Rivoniaina Tantely RABEMANANJARA](https://www.linkedin.com/in/tantely-rivoniaina-rabemananjara/) (Madagascar 🇲🇬)

