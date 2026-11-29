
import streamlit as st
import pulp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations

# =====================================================
# 1. CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="OptiPL - Programmation linéaire",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #2563eb;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
div[data-testid="stMetric"] {
    background-color: rgba(100,120,150,0.08);
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# 2. FONCTIONS MATHEMATIQUES
# =====================================================

def est_satisfait(valeur, relation, rhs, tolerance=1e-7):
    if relation == "<=":
        return valeur <= rhs + tolerance
    elif relation == ">=":
        return valeur >= rhs - tolerance
    return abs(valeur - rhs) <= tolerance


def calculer_sommets(contraintes):
    """
    Recherche les intersections des droites
    et conserve celles qui satisfont toutes
    les contraintes et les conditions x,y >= 0.
    """

    droites = [
        (1, 0, 0),
        (0, 1, 0)
    ]

    for c in contraintes:
        droites.append((c["a"], c["b"], c["rhs"]))

    points = []

    for d1, d2 in combinations(droites, 2):
        a1, b1, c1 = d1
        a2, b2, c2 = d2

        determinant = a1 * b2 - a2 * b1

        if abs(determinant) < 1e-10:
            continue

        x = (c1 * b2 - c2 * b1) / determinant
        y = (a1 * c2 - a2 * c1) / determinant

        if x < -1e-7 or y < -1e-7:
            continue

        valide = True

        for contrainte in contraintes:
            valeur = (
                contrainte["a"] * x
                + contrainte["b"] * y
            )

            if not est_satisfait(
                valeur,
                contrainte["relation"],
                contrainte["rhs"]
            ):
                valide = False
                break

        if valide:
            if not any(
                np.allclose([x, y], p, atol=1e-7)
                for p in points
            ):
                points.append([max(0, x), max(0, y)])

    return points


def tracer_graphique(contraintes, sommets, solution=None):

    fig, ax = plt.subplots(figsize=(10, 7))

    limites = [10.0]

    for c in contraintes:
        limites.append(abs(c["rhs"]) + 5)

    for x, y in sommets:
        limites.extend([x + 3, y + 3])

    if solution:
        limites.extend([
            solution[0] + 3,
            solution[1] + 3
        ])

    limite = max(limites)
    limite = min(max(limite, 10), 1000)

    valeurs_x = np.linspace(0, limite, 500)

    couleurs = plt.cm.tab10.colors

    # Tracer les contraintes
    for i, c in enumerate(contraintes):

        a = c["a"]
        b = c["b"]
        rhs = c["rhs"]

        if abs(b) > 1e-10:
            valeurs_y = (rhs - a * valeurs_x) / b

            ax.plot(
                valeurs_x,
                valeurs_y,
                label=f"{c['nom']}: {a}x + {b}y {c['relation']} {rhs}",
                color=couleurs[i % len(couleurs)]
            )

        elif abs(a) > 1e-10:
            position = rhs / a

            ax.axvline(
                position,
                label=f"{c['nom']}: x = {position:.2f}",
                color=couleurs[i % len(couleurs)]
            )

    # Zone réalisable
    if len(sommets) >= 3:

        centre_x = np.mean([p[0] for p in sommets])
        centre_y = np.mean([p[1] for p in sommets])

        sommets_ordonnes = sorted(
            sommets,
            key=lambda p: np.arctan2(
                p[1] - centre_y,
                p[0] - centre_x
            )
        )

        polygon_x = [p[0] for p in sommets_ordonnes]
        polygon_y = [p[1] for p in sommets_ordonnes]

        ax.fill(
            polygon_x,
            polygon_y,
            color="lightgreen",
            alpha=0.35,
            label="Zone réalisable"
        )

    # Sommets
    if sommets:
        xs = [p[0] for p in sommets]
        ys = [p[1] for p in sommets]

        ax.scatter(
            xs,
            ys,
            color="darkgreen",
            s=55,
            zorder=5,
            label="Sommets réalisables"
        )

        for i, (x, y) in enumerate(sommets):
            ax.annotate(
                f"S{i+1} ({x:.2f}, {y:.2f})",
                (x, y),
                xytext=(6, 7),
                textcoords="offset points",
                fontsize=8
            )

    # Solution optimale
    if solution:
        ax.scatter(
            solution[0],
            solution[1],
            color="red",
            marker="*",
            s=250,
            zorder=10,
            label="Solution optimale"
        )

    ax.set_xlim(0, limite)
    ax.set_ylim(0, limite)

    ax.set_xlabel("Variable x")
    ax.set_ylabel("Variable y")

    ax.set_title("Représentation graphique du programme linéaire")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_aspect("auto")

    return fig


# =====================================================
# 3. EN-TETE
# =====================================================

st.markdown(
    '<p class="main-title">📊 OptiPL</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Application interactive de résolution des programmes linéaires</p>',
    unsafe_allow_html=True
)

st.divider()

# =====================================================
# 4. NAVIGATION
# =====================================================

menu = st.sidebar.radio(
    "MENU PRINCIPAL",
    [
        "🏠 Accueil",
        "📝 Modélisation",
        "📈 Résolution graphique",
        "🧮 Résolution numérique",
        "📋 Résultats",
        "ℹ️ À propos"
    ]
)

# =====================================================
# 5. STOCKAGE DES DONNEES
# =====================================================

if "modele" not in st.session_state:
    st.session_state.modele = None

if "resultats" not in st.session_state:
    st.session_state.resultats = None

if "sommets" not in st.session_state:
    st.session_state.sommets = []


# =====================================================
# 6. PAGE ACCUEIL
# =====================================================

if menu == "🏠 Accueil":

    st.title("Bienvenue dans OptiPL")

    st.write("""
    OptiPL est une application destinée à la modélisation
    et à la résolution des problèmes de programmation linéaire.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.info("""
        **Modélisation**

        Définition de la fonction objectif,
        des variables et des contraintes.
        """)

        st.success("""
        **Résolution graphique**

        Tracé des droites, recherche des
        intersections et zone réalisable.
        """)

    with col2:
        st.warning("""
        **Résolution numérique**

        Calcul de la solution optimale
        avec PuLP et CBC.
        """)

        st.info("""
        **Analyse des résultats**

        Valeurs optimales, sommets,
        statut et exportation.
        """)

    st.subheader("Exemple de programme linéaire")

    st.latex(r"\max Z = 3x + 2y")

    st.latex(r"""
    \begin{cases}
    x+y\leq 10\\
    2x+y\leq 15\\
    x\geq 0,\ y\geq 0
    \end{cases}
    """)

    st.caption("Exemple pédagogique de programmation linéaire.")


# =====================================================
# 7. PAGE MODELISATION
# =====================================================

elif menu == "📝 Modélisation":

    st.title("Construction du programme linéaire")

    st.write("Définis les caractéristiques de ton problème.")

    with st.form("formulaire_modele"):

        nom_probleme = st.text_input(
            "Nom du problème",
            "Mon problème linéaire"
        )

        objectif = st.selectbox(
            "Sens de l'optimisation",
            ["Maximisation", "Minimisation"]
        )

        st.subheader("Variables de décision")

        n_variables = st.number_input(
            "Nombre de variables",
            min_value=1,
            max_value=10,
            value=2,
            step=1
        )

        variables = []

        for i in range(int(n_variables)):

            col1, col2, col3 = st.columns(3)

            with col1:
                nom = st.text_input(
                    f"Nom de la variable {i+1}",
                    f"x{i+1}",
                    key=f"nom_var_{i}"
                )

            with col2:
                coefficient = st.number_input(
                    f"Coefficient objectif de {nom}",
                    value=float(3 if i == 0 else 2 if i == 1 else 0),
                    key=f"obj_{i}"
                )

            with col3:
                categorie = st.selectbox(
                    f"Type de {nom}",
                    ["Continue", "Entière", "Binaire"],
                    key=f"type_{i}"
                )

            variables.append({
                "nom": nom,
                "coefficient": coefficient,
                "categorie": categorie
            })

        st.subheader("Contraintes")

        n_contraintes = st.number_input(
            "Nombre de contraintes",
            min_value=0,
            max_value=30,
            value=2,
            step=1
        )

        contraintes = []

        for i in range(int(n_contraintes)):

            st.markdown(f"**Contrainte {i+1}**")

            valeurs = []

            colonnes = st.columns(
                len(variables) + 2
            )

            for j, variable in enumerate(variables):

                with colonnes[j]:
                    coef = st.number_input(
                        f"Coef. {variable['nom']}",
                        value=float(
                            1 if i == 0
                            else 2 if i == 1 and j == 0
                            else 1 if i == 1 and j == 1
                            else 0
                        ),
                        key=f"coef_{i}_{j}"
                    )

                valeurs.append(coef)

            with colonnes[-2]:
                relation = st.selectbox(
                    "Relation",
                    ["<=", ">=", "="],
                    key=f"relation_{i}"
                )

            with colonnes[-1]:
                rhs = st.number_input(
                    "Second membre",
                    value=float(10 if i == 0 else 15 if i == 1 else 0),
                    key=f"rhs_{i}"
                )

            contraintes.append({
                "nom": f"C{i+1}",
                "coefficients": valeurs,
                "relation": relation,
                "rhs": rhs
            })

        st.subheader("Bornes des variables")

        st.caption(
            "Toutes les variables sont supposées non négatives par défaut."
        )

        bornes = []

        for i, variable in enumerate(variables):

            if variable["categorie"] == "Binaire":
                bornes.append({
                    "min": 0,
                    "max": 1
                })
                st.write(f"{variable['nom']} : 0 ou 1")

            else:
                col1, col2 = st.columns(2)

                with col1:
                    minimum = st.number_input(
                        f"Borne inférieure de {variable['nom']}",
                        value=0.0,
                        key=f"min_{i}"
                    )

                with col2:
                    utiliser_max = st.checkbox(
                        f"Définir une borne supérieure pour {variable['nom']}",
                        key=f"check_max_{i}"
                    )

                    maximum = None

                    if utiliser_max:
                        maximum = st.number_input(
                            f"Borne supérieure de {variable['nom']}",
                            value=100.0,
                            key=f"max_{i}"
                        )

                bornes.append({
                    "min": minimum,
                    "max": maximum
                })

        valider = st.form_submit_button(
            "Enregistrer le programme",
            type="primary",
            use_container_width=True
        )

    if valider:

        noms = [v["nom"] for v in variables]

        if any(not nom.strip() for nom in noms):
            st.error("Les noms des variables ne peuvent pas être vides.")

        elif len(set(noms)) != len(noms):
            st.error("Chaque variable doit avoir un nom unique.")

        elif any(
            b["max"] is not None and b["max"] < b["min"]
            for b in bornes
        ):
            st.error("Une borne supérieure ne peut pas être inférieure à la borne inférieure.")

        else:

            st.session_state.modele = {
                "nom": nom_probleme,
                "objectif": objectif,
                "variables": variables,
                "contraintes": contraintes,
                "bornes": bornes
            }

            st.session_state.resultats = None
            st.session_state.sommets = []

            st.success("Programme enregistré avec succès !")

    # Affichage du modèle enregistré
    if st.session_state.modele:

        m = st.session_state.modele

        st.divider()
        st.subheader("Modèle enregistré")

        termes = [
            f"({v['coefficient']}) {v['nom']}"
            for v in m["variables"]
        ]

        signe = "Maximiser" if m["objectif"] == "Maximisation" else "Minimiser"

        st.write(f"**{signe} :** " + " + ".join(termes))

        for c in m["contraintes"]:

            expression = " + ".join(
                f"({coef}) {var['nom']}"
                for coef, var in zip(
                    c["coefficients"],
                    m["variables"]
                )
            )

            st.write(
                f"{expression} {c['relation']} {c['rhs']}"
            )

        st.write("Bornes :")

        for v, b in zip(m["variables"], m["bornes"]):
            st.write(
                f"{b['min']} ≤ {v['nom']} ≤ "
                f"{b['max'] if b['max'] is not None else '∞'}"
            )


# =====================================================
# 8. CONSTRUCTION ET RESOLUTION DU MODELE
# =====================================================

elif menu == "🧮 Résolution numérique":

    st.title("Résolution numérique avec PuLP")

    m = st.session_state.modele

    if not m:
        st.warning("Commence par enregistrer un programme dans Modélisation.")

    else:

        if st.button("🚀 Résoudre le programme", type="primary"):

            try:

                sens = (
                    pulp.LpMaximize
                    if m["objectif"] == "Maximisation"
                    else pulp.LpMinimize
                )

                prob = pulp.LpProblem(m["nom"], sens)

                variables_pulp = []

                for v, b in zip(m["variables"], m["bornes"]):

                    cat = {
                        "Continue": pulp.LpContinuous,
                        "Entière": pulp.LpInteger,
                        "Binaire": pulp.LpBinary
                    }[v["categorie"]]

                    variable = prob.add_variable(
                        v["nom"],
                        lowBound=b["min"],
                        upBound=b["max"],
                        cat=cat
                    )

                    variables_pulp.append(variable)

                expression_objectif = pulp.lpSum(
                    v["coefficient"] * variable
                    for v, variable in zip(
                        m["variables"],
                        variables_pulp
                    )
                )

                prob += expression_objectif

                for c in m["contraintes"]:

                    expression = pulp.lpSum(
                        coef * variable
                        for coef, variable in zip(
                            c["coefficients"],
                            variables_pulp
                        )
                    )

                    if c["relation"] == "<=":
                        prob += expression <= c["rhs"], c["nom"]

                    elif c["relation"] == ">=":
                        prob += expression >= c["rhs"], c["nom"]

                    else:
                        prob += expression == c["rhs"], c["nom"]

                # Résolution avec CBC
                solve_stats = prob.solve(
                    pulp.COIN_CMD(msg=False)
                )

                statut = solve_stats.status_str

                valeurs = {}

                if statut == "Optimal":

                    for v, variable in zip(
                        m["variables"],
                        variables_pulp
                    ):
                        valeurs[v["nom"]] = variable.value()

                    resultat_objectif = pulp.value(
                        prob.objective
                    )

                    st.session_state.resultats = {
                        "statut": statut,
                        "valeurs": valeurs,
                        "objectif": resultat_objectif,
                        "probleme": prob
                    }

                    st.success("Résolution terminée avec succès !")

                else:

                    st.session_state.resultats = {
                        "statut": statut,
                        "valeurs": {},
                        "objectif": None,
                        "probleme": prob
                    }

                    st.warning(
                        f"Le solveur a retourné le statut : {statut}"
                    )

            except Exception as e:

                st.error(f"Erreur pendant la résolution : {e}")

        # Afficher les résultats sauvegardés
        r = st.session_state.resultats

        if r:

            st.divider()
            st.subheader("Résultat du solveur")

            st.write("Statut :", r["statut"])

            if r["statut"] == "Optimal":

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Valeur optimale de Z",
                        f"{r['objectif']:.6g}"
                    )

                with col2:
                    st.metric(
                        "Nombre de variables",
                        len(r["valeurs"])
                    )

                st.write("**Valeurs des variables :**")

                tableau = pd.DataFrame({
                    "Variable": list(r["valeurs"].keys()),
                    "Valeur optimale": list(r["valeurs"].values())
                })

                st.dataframe(
                    tableau,
                    use_container_width=True,
                    hide_index=True
                )


# =====================================================
# 9. RESOLUTION GRAPHIQUE
# =====================================================

elif menu == "📈 Résolution graphique":

    st.title("Résolution graphique")

    m = st.session_state.modele

    if not m:

        st.warning("Enregistre d'abord un programme linéaire.")

    elif len(m["variables"]) != 2:

        st.warning(
            "La méthode graphique présentée ici nécessite exactement deux variables."
        )

    elif any(
        v["categorie"] != "Continue"
        for v in m["variables"]
    ):

        st.warning(
            "Le graphique représente la région réalisable continue. "
            "Pour une interprétation graphique exacte des problèmes entiers "
            "ou binaires, il faut afficher séparément les points admissibles."
        )

    else:

        x_name = m["variables"][0]["nom"]
        y_name = m["variables"][1]["nom"]

        contraintes_graphique = []

        for c in m["contraintes"]:

            contraintes_graphique.append({
                "nom": c["nom"],
                "a": c["coefficients"][0],
                "b": c["coefficients"][1],
                "relation": c["relation"],
                "rhs": c["rhs"]
            })

        sommets = calculer_sommets(
            contraintes_graphique
        )

        st.subheader("Zone réalisable et sommets")

        if len(sommets) == 0:

            st.error(
                "Aucun sommet réalisable trouvé. "
                "Le problème peut être irréalisable ou avoir une région "
                "réalisable sans sommet."
            )

        else:

            st.session_state.sommets = sommets

            r = st.session_state.resultats

            solution_graphique = None

            if r and r["statut"] == "Optimal":
                solution_graphique = (
                    r["valeurs"].get(x_name),
                    r["valeurs"].get(y_name)
                )

            fig = tracer_graphique(
                contraintes_graphique,
                sommets,
                solution_graphique
            )

            st.pyplot(fig)
            plt.close(fig)

            tableau_sommets = pd.DataFrame(
                sommets,
                columns=[x_name, y_name]
            )

            st.subheader("Coordonnées des sommets")

            st.dataframe(
                tableau_sommets,
                use_container_width=True,
                hide_index=True
            )

            if r and r["statut"] == "Optimal":

                st.success(
                    "La solution numérique est représentée par l'étoile rouge."
                )

            else:

                st.info(
                    "Résous le programme dans la page Résolution numérique "
                    "pour afficher le point optimal."
                )

        st.caption(
            "Le graphique montre les droites et les sommets admissibles "
            "dans le premier quadrant. Une région non bornée peut nécessiter "
            "une analyse complémentaire."
        )


# =====================================================
# 10. PAGE RESULTATS
# =====================================================

elif menu == "📋 Résultats":

    st.title("Rapport des résultats")

    r = st.session_state.resultats
    m = st.session_state.modele

    if not m:

        st.warning("Aucun programme n'a été enregistré.")

    elif not r:

        st.warning(
            "Aucune résolution effectuée. Va dans Résolution numérique."
        )

    else:

        st.subheader(m["nom"])

        st.write("Statut :", r["statut"])

        if r["statut"] == "Optimal":

            st.metric(
                "Valeur optimale",
                f"{r['objectif']:.6g}"
            )

            df = pd.DataFrame(
                list(r["valeurs"].items()),
                columns=["Variable", "Valeur optimale"]
            )

            st.subheader("Valeurs optimales")

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            # Vérification des contraintes
            st.subheader("Vérification des contraintes")

            verification = []

            for c in m["contraintes"]:

                valeur = sum(
                    coef * r["valeurs"][v["nom"]]
                    for coef, v in zip(
                        c["coefficients"],
                        m["variables"]
                    )
                )

                valide = est_satisfait(
                    valeur,
                    c["relation"],
                    c["rhs"]
                )

                verification.append({
                    "Contrainte": c["nom"],
                    "Valeur calculée": valeur,
                    "Relation": c["relation"],
                    "Second membre": c["rhs"],
                    "Respectée": "Oui" if valide else "Non"
                })

            st.dataframe(
                pd.DataFrame(verification),
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "📥 Télécharger les variables en CSV",
                df.to_csv(index=False).encode("utf-8-sig"),
                file_name="resultats_optipl.csv",
                mime="text/csv"
            )

            rapport = (
                f"RAPPORT OPTIPL\n"
                f"====================\n"
                f"Problème : {m['nom']}\n"
                f"Objectif : {m['objectif']}\n"
                f"Statut : {r['statut']}\n"
                f"Valeur optimale : {r['objectif']}\n\n"
                f"VARIABLES :\n"
            )

            for nom, valeur in r["valeurs"].items():
                rapport += f"{nom} = {valeur}\n"

            st.download_button(
                "📄 Télécharger le rapport TXT",
                rapport,
                file_name="rapport_optipl.txt",
                mime="text/plain"
            )


# =====================================================
# 11. PAGE A PROPOS
# =====================================================

elif menu == "ℹ️ À propos":

    st.title("À propos de OptiPL")

    st.write("""
    OptiPL est une application pédagogique de recherche opérationnelle.

    Elle permet de construire et de résoudre des problèmes
    de programmation linéaire à l'aide de Python.
    """)

    st.subheader("Technologies")

    st.write("""
    - Python
    - Streamlit
    - PuLP
    - CBC
    - NumPy
    - Pandas
    - Matplotlib
    """)

    st.info(
        "OptiPL : modéliser, visualiser et optimiser."
    )


# =====================================================
# 12. PIED DE PAGE
# =====================================================

st.divider()

st.caption(
    "OptiPL | Application de programmation linéaire | "
    "Version 1.0"
)

