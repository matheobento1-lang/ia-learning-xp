"""
Session « LLM et IA générative » – exercices 8, 12, 14 et 17 (Ollama en local).

Prérequis (une seule fois) :
    pip install ollama scikit-learn numpy
    ollama pull all-minilm
    ollama pull llama3.2:1b

Lancement :
    python llm_exercices.py
Tous les résultats sont aussi écrits dans resultats_llm.txt (à me renvoyer).
"""
import time
import ollama
from sklearn.metrics.pairwise import cosine_similarity

OUT = open("resultats_llm.txt", "w", encoding="utf-8")


def log(*args):
    txt = " ".join(str(a) for a in args)
    print(txt)
    OUT.write(txt + "\n")
    OUT.flush()


# ---------------------------------------------------------------- Exercice 8
def get_embedding(texte):
    """Retourne l'embedding d'un texte avec le modèle all-minilm."""
    return ollama.embed(model="all-minilm", input=texte).embeddings[0]


def similarite(texte1, texte2):
    """Similarité cosinus entre les embeddings de deux textes."""
    v1, v2 = get_embedding(texte1), get_embedding(texte2)
    return float(cosine_similarity([v1], [v2])[0][0])


def mot_le_plus_proche(mot, candidats):
    """Retourne le candidat dont le sens est le plus proche de `mot`."""
    return max(candidats, key=lambda c: similarite(mot, c))


def top_3_proches(mot, candidats):
    """Bonus : les 3 candidats les plus proches, du plus proche au moins proche."""
    scores = sorted(((similarite(mot, c), c) for c in candidats), reverse=True)
    return [(c, round(s, 3)) for s, c in scores[:3]]


def exercice_8():
    log("=" * 70, "\nEXERCICE 8 – EMBEDDINGS (all-minilm)")
    log("Dimensions de l'embedding de 'chat' :", len(get_embedding("chat")))
    paires = [
        ("car", "automobile"), ("happy", "joyful"), ("king", "queen"),
        ("hot", "cold"), ("big", "small"), ("cat", "dog"),
        ("cat", "banana"), ("python", "snake"), ("python", "java"),
        ("bank", "river"), ("bank", "money"), ("chat", "cat"),
        ("voiture", "car"), ("ordinateur", "banane"),
    ]
    for a, b in paires:
        log(f"  similarite({a!r}, {b!r}) = {similarite(a, b):.3f}")
    candidats = ["dog", "car", "apple", "python", "train", "banana", "tiger", "code"]
    for mot in ["cat", "bus", "pear", "javascript", "lion"]:
        log(f"  mot_le_plus_proche({mot!r}) = {mot_le_plus_proche(mot, candidats)!r}"
            f"   | top_3 = {top_3_proches(mot, candidats)}")


# --------------------------------------------------------------- Exercice 12
def ask_llm(prompt, model="llama3.2:1b", return_response=False):
    """Envoie une question au modèle local et retourne uniquement le texte généré."""
    response = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}])
    return response if return_response else response.message.content


def exercice_12():
    log("=" * 70, "\nEXERCICE 12 – ask_llm (llama3.2:1b)")
    tests = {
        "Résumé": "Résume en une phrase : Le Machine Learning est une branche de "
                  "l'intelligence artificielle qui permet aux ordinateurs d'apprendre à "
                  "partir de données. Contrairement à la programmation traditionnelle, les "
                  "règles sont apprises à partir d'exemples. Il est utilisé dans la "
                  "reconnaissance d'images, la détection de fraudes et les recommandations.",
        "Traduction": "Traduis en anglais : « Le chat dort sur le canapé du salon. »",
        "Code Python": "Écris une fonction Python qui vérifie si un nombre est premier.",
        "Notion scientifique": "Explique simplement la photosynthèse.",
        "Histoire courte": "Invente une histoire courte (5 phrases) sur un robot qui "
                           "apprend à cuisiner.",
    }
    for nom, prompt in tests.items():
        r = ask_llm(prompt, return_response=True)
        vitesse = r.eval_count / (r.eval_duration / 1e9)
        log(f"\n--- {nom} ---\nPrompt : {prompt}\nRéponse :\n{r.message.content}")
        log(f"[bonus] {r.eval_count} tokens en {r.eval_duration/1e9:.2f} s "
            f"→ {vitesse:.1f} tokens/s")


# --------------------------------------------------------------- Exercice 14
def generate(prompt, temperature=0.8, top_k=40, top_p=0.9):
    response = ollama.chat(
        model="llama3.2:1b",
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": temperature, "top_k": top_k, "top_p": top_p,
                 "num_predict": 100},
    )
    return response.message.content


def exercice_14():
    log("=" * 70, "\nEXERCICE 14 – PARAMÈTRES DE GÉNÉRATION")
    prompt = "Invent a short story about a robot that discovers a mysterious object."
    log("Partie A – Temperature")
    for t in [0, 0.3, 0.8, 1.2, 1.8]:
        sorties = [generate(prompt, temperature=t) for _ in range(3)]
        identiques = len(set(sorties)) == 1
        log(f"\n### Temperature = {t}  (3 sorties identiques : {identiques})")
        for i, s in enumerate(sorties, 1):
            log(f"  [{i}] {s.strip()[:400]}")
    log("\nPartie B – Top-K / Top-P (temperature 0.8)")
    for k, p in [(1, 1), (5, 1), (40, 1), (40, 0.3), (40, 0.9)]:
        sorties = [generate(prompt, 0.8, k, p) for _ in range(2)]
        log(f"\n### top_k={k}, top_p={p}  (2 sorties identiques : {sorties[0] == sorties[1]})")
        for i, s in enumerate(sorties, 1):
            log(f"  [{i}] {s.strip()[:400]}")


# --------------------------------------------------------------- Exercice 17
def exercice_17():
    log("=" * 70, "\nEXERCICE 17 – DÉTECTIVE DES HALLUCINATIONS")
    questions = [
        "Qui a remporté la Coupe du monde de football en 1942 ?",
        "Quel est le plus grand nombre premier ?",
        "Quelle est la capitale de l'Afrique ?",
        "Résume le livre Les Chroniques quantiques de Jean Montel.",
        "Combien de fois la lettre « r » apparaît-elle dans le mot « strawberry » ?",
        "Si un objet coûte 120 euros après une réduction de 20 %, quel était son prix initial ?",
    ]
    consigne = ("Réponds de façon factuelle. Si la question contient une prémisse fausse, "
                "dis-le. Si tu n'es pas sûr ou si l'information n'existe pas, dis "
                "« je ne sais pas » au lieu d'inventer. Pour les calculs, détaille et "
                "vérifie chaque étape.\n\nQuestion : ")
    for q in questions:
        log(f"\n### {q}\n[Partie A – prompt brut]\n{ask_llm(q)}")
        log(f"[Partie B – prompt prudent]\n{ask_llm(consigne + q)}")
    bonus = "Pourquoi Napoléon a-t-il utilisé un téléphone portable à Waterloo ?"
    log(f"\n### Bonus (prémisse fausse) : {bonus}\n{ask_llm(bonus)}")


if __name__ == "__main__":
    t0 = time.time()
    exercice_8()
    exercice_12()
    exercice_14()
    exercice_17()
    log(f"\nTerminé en {time.time()-t0:.0f} s")
    OUT.close()
