# modele.py · MIA 506, journée 1 · votre code des étapes 1 à 9, rassemblé par la page du cours.
# Le service app.py importe ce fichier : il lit les données, entraîne le modèle et définit predire().

# ---------------- étape 1 ----------------
import pandas as pd

df = pd.read_csv("jappo_transactions.csv", parse_dates=["date_heure"])
print(df.shape[0], "opérations,", df.shape[1], "colonnes")
df.head(8)

# ---------------- étape 2 ----------------
nb_fraudes = int((df["fraude"] == 1).sum()) # le nombre d'opérations dont la colonne fraude vaut 1
taux_fraude =100 * df["fraude"].mean()
    #nb_fraudes / len(df) * 100 
   # la part des fraudes, en % (par exemple 2.5)

print(nb_fraudes, "fraudes, soit", taux_fraude, "% des opérations")

# ---------------- étape 3 ----------------
part_appareil_fraude =100 * df[df["fraude"] == 1]["nouvel_appareil"].mean()     # en % : parmi les fraudes, la part faite depuis un nouvel appareil
part_appareil_honnete = 100 * df[df["fraude"] == 0]["nouvel_appareil"].mean()    # en % : la même part parmi les opérations honnêtes

print(part_appareil_fraude, part_appareil_honnete)

# Explorez ensuite librement. Deux exemples à adapter :
# df.groupby("fraude")["montant_fcfa"].mean()
# df.groupby(df["date_heure"].dt.hour)["fraude"].mean()

# ---------------- étape 4 ----------------
coupure = pd.Timestamp("2026-10-25")
train = df[df["date_heure"] < coupure]     # les opérations avant le 25 octobre 2026
test =  df[df["date_heure"] >= coupure]      # les opérations à partir du 25 octobre 2026

print(len(train), "opérations pour entraîner,", len(test), "pour tester")

# ---------------- étape 5 ----------------
def preparer(d):
    d = d.copy()
    d["date_heure"] = pd.to_datetime(d["date_heure"])     # sur le serveur, la date arrive comme un texte
    X = pd.DataFrame(index=d.index)
    X["montant_fcfa"] = d["montant_fcfa"]
    X["nouvel_appareil"] = d["nouvel_appareil"]
    X["nouveau_beneficiaire"]=d["nouveau_beneficiaire"]
    X["anciennete_compte_jours"]=d["anciennete_compte_jours"]
    X["est_envoi"] = (d["type_operation"] == "envoi").astype(int)
    X["est_retrait"] = (d["type_operation"] == "retrait").astype(int)
    X["matin"] = (d["date_heure"].dt.hour < 10).astype(int)
        # Ajoutez ici au moins trois variables.

    return X

X_train, y_train = preparer(train), train["fraude"]
X_test, y_test = preparer(test), test["fraude"]
print(X_train.shape)
X_train.head()

# ---------------- étape 6 ----------------
from sklearn.linear_model import LogisticRegression  # amène la régression logistique
from sklearn.preprocessing import StandardScaler  # met les colonnes à la même échelle
from sklearn.pipeline import Pipeline

modele = Pipeline([
    ("echelle", StandardScaler()),
    ("regression", LogisticRegression(class_weight="balanced", max_iter=1000)),
])

modele.fit(X_train, y_train)

print("Modèle entraîné :", modele)

# ---------------- étape 7 ----------------
SEUIL = 0.5
proba = modele.predict_proba(X_test)[:, 1]     # la probabilité de fraude de chaque opération de test

fraudes_bloquees =int(((proba >= SEUIL) & (y_test == 1)).sum())     # fraudes dont la probabilité atteint le seuil
fraudes_passees = int(((proba < SEUIL) & (y_test == 1)).sum())     # fraudes sous le seuil
honnetes_bloques =int(((proba >= SEUIL) & (y_test == 0)).sum())     # opérations honnêtes dont la probabilité atteint le seuil

print(fraudes_bloquees, "fraudes bloquées,", fraudes_passees, "fraudes passées,", honnetes_bloques, "clients honnêtes bloqués")

# ---------------- étape 8 ----------------
proba = modele.predict_proba(X_test)[:, 1]
lignes = []
for s in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
    b = proba >= s
    lignes.append({"seuil": s,
                   "fraudes_bloquees": int((b & (y_test == 1)).sum()),
                   "honnetes_bloques": int((b & (y_test == 0)).sum())})
print(pd.DataFrame(lignes).to_string(index=False))

SEUIL_FINAL =0.95

# ---------------- étape 9 ----------------

# ==========================================
# 1. VARIABLES UTILISEES PAR LE MODELE
# ==========================================

VARIABLES_BRUTES = [
    "date_heure",
    "type_operation",
    "montant_fcfa",
    "solde_avant_fcfa",
    "anciennete_compte_jours",
    "nb_operations_24h",
    "nouveau_beneficiaire",
    "nouvel_appareil"
]


# ==========================================
# 2. FONCTION DE PREDICTION
# ==========================================

def predire(operation):

    # Vérifier les champs manquants
    manquants = [
        c for c in VARIABLES_BRUTES
        if c not in operation
    ]

    if manquants:
        return {
            "erreur": "champs manquants : " + ", ".join(manquants)
        }

    # Calculer la probabilité de fraude
    p = float(
        modele.predict_proba(
            preparer(pd.DataFrame([operation]))
        )[0, 1]
    )

    # Déterminer la décision
    decision = "bloquer" if p >= SEUIL_FINAL else "accepter"

    return {
        "probabilite_fraude": round(p, 3),
        "decision": decision
    }


# ==========================================
# 3. OPERATION SUSPECTE
# ==========================================

suspecte = {
    "date_heure": "2026-11-20 03:12:00",
    "type_operation": "envoi",
    "montant_fcfa": 180000,
    "solde_avant_fcfa": 185000,
    "anciennete_compte_jours": 900,
    "nb_operations_24h": 6,
    "nouveau_beneficiaire": 1,
    "nouvel_appareil": 1
}


# ==========================================
# 4. OPERATION ORDINAIRE
# ==========================================

ordinaire = {
    "date_heure": "2026-11-20 11:40:00",
    "type_operation": "paiement_marchand",
    "montant_fcfa": 3500,
    "solde_avant_fcfa": 42000,
    "anciennete_compte_jours": 650,
    "nb_operations_24h": 2,
    "nouveau_beneficiaire": 0,
    "nouvel_appareil": 0
}


# ==========================================
# 5. AFFICHAGE DES PREDICTIONS
# ==========================================

print("OPERATION SUSPECTE :")
print(predire(suspecte))

print("\nOPERATION ORDINAIRE :")
print(predire(ordinaire))


# ==========================================
# 6. TESTS AUTOMATIQUES
# ==========================================

tests = [
    (
        "Opération suspecte",
        lambda: predire(suspecte)["decision"] == "bloquer"
    ),
    (
        "Opération ordinaire",
        lambda: predire(ordinaire)["decision"] == "accepter"
    ),
    (
        "Détection des champs manquants",
        lambda: "erreur" in predire({"type_operation": "envoi"})
    ),
    (
        "Nom des champs manquants",
        lambda: "date_heure" in predire({"type_operation": "envoi"})["erreur"]
    ),
    (
        "Probabilité comprise entre 0 et 1",
        lambda: 0 <= predire(suspecte)["probabilite_fraude"] <= 1
    ),
    (
        "Gestion d'un solde égal à zéro",
        lambda: predire(dict(ordinaire, solde_avant_fcfa=0))["decision"] in ("bloquer", "accepter")
    ),
    (
        "Gestion d'un montant énorme",
        lambda: predire(dict(suspecte, montant_fcfa=10_000_000))["decision"] == "bloquer"
    )
]


# ==========================================
# 7. EXECUTION ET VERIFICATION DES TESTS
# ==========================================

print("\n========== RESULTATS DES TESTS ==========")

nombre_reussis = 0
nombre_echecs = 0

for nom, test in tests:

    try:
        resultat = test()

        if resultat:
            print("[OK]", nom)
            nombre_reussis += 1
        else:
            print("[ECHEC]", nom)
            nombre_echecs += 1

    except Exception as e:
        print("[ERREUR]", nom, ":", e)
        nombre_echecs += 1


print("\n========== BILAN ==========")
print("Tests réussis :", nombre_reussis)
print("Tests échoués :", nombre_echecs)

if nombre_echecs == 0:
    print("Tous les tests passent !")
else:
    print("Certains tests nécessitent une vérification.")
