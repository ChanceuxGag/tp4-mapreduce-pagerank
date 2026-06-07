"""
============================================================================
 Benchmark (consigne 2) : version CLASSIQUE vs version MAPREDUCE
============================================================================
On lance les deux implementations sur des graphes de taille croissante.
La version classique (matrice dense O(N^2)) est protegee par un TIMEOUT
pour ne pas "y perdre la journee".

Timeout compatible Windows/Mac/Linux : on passe une "deadline" a la
fonction classique, qui s'interrompt elle-meme si elle la depasse
(on n'utilise PAS signal.SIGALRM, qui n'existe pas sous Windows).

Garde-fou memoire : au-dela de CAP_CLASSIQUE pages, la matrice dense N x N
deviendrait trop grosse pour la RAM ; on ne la construit donc pas et on
note directement la version classique comme "non viable (timeout)".
============================================================================
"""

import time
import json

from pagerank import (
    generer_graphe,
    pagerank_classique,
    pagerank_mapreduce,
    top,
)


TIMEOUT = 25.0          # secondes : au-dela, la version classique est "hors-jeu"
CAP_CLASSIQUE = 4000    # au-dela de cette taille, on ne construit pas la matrice dense
                        # (N=4000 -> matrice de 16 millions de cases, deja lourde)

# tailles de graphe testees (nombre de pages web)
TAILLES = [10, 50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000]

resultats = []

print(f"{'N pages':>8} | {'liens E':>9} | {'classique (s)':>16} | {'mapreduce (s)':>14} | {'gain':>8}")
print("-" * 72)

for n in TAILLES:
    g = generer_graphe(n, moy_liens_sortants=4, graine=42)
    nb_liens = sum(len(v) for v in g.values())

    # --- version classique avec timeout (et garde-fou memoire) ---
    if n > CAP_CLASSIQUE:
        # matrice dense trop grosse : on n'essaie meme pas (sinon risque de
        # saturer la RAM). C'est precisement la limite qu'on veut illustrer.
        t_classique = None
        note_classique = f">{TIMEOUT:.0f}s / RAM"
    else:
        t0 = time.perf_counter()
        try:
            pagerank_classique(g, deadline=t0 + TIMEOUT)
            t_classique = time.perf_counter() - t0
            note_classique = f"{t_classique:.4f}"
        except TimeoutError:
            t_classique = None
            note_classique = f">{TIMEOUT:.0f} (timeout)"

    # --- version mapreduce (sans timeout, elle echelle) ---
    t0 = time.perf_counter()
    res_m, it_m = pagerank_mapreduce(g)
    t_mapreduce = time.perf_counter() - t0

    gain = f"x{t_classique / t_mapreduce:.1f}" if t_classique else "N/A"

    print(f"{n:>8} | {nb_liens:>9} | {note_classique:>16} | {t_mapreduce:>14.4f} | {gain:>8}")

    resultats.append({
        "n_pages": n,
        "n_liens": nb_liens,
        "temps_classique_s": t_classique,
        "temps_mapreduce_s": t_mapreduce,
        "timeout_atteint": t_classique is None,
        "gain": (t_classique / t_mapreduce) if t_classique else None,
    })

# sauvegarde pour le rapport
with open("resultats.json", "w") as f:
    json.dump(resultats, f, indent=2)

with open("resultats.csv", "w") as f:
    f.write("n_pages,n_liens,temps_classique_s,temps_mapreduce_s,timeout_atteint,gain\n")
    for r in resultats:
        f.write("{n_pages},{n_liens},{c},{m},{to},{g}\n".format(
            n_pages=r["n_pages"], n_liens=r["n_liens"],
            c=("" if r["temps_classique_s"] is None else f"{r['temps_classique_s']:.6f}"),
            m=f"{r['temps_mapreduce_s']:.6f}",
            to=r["timeout_atteint"],
            g=("" if r["gain"] is None else f"{r['gain']:.3f}"),
        ))

print("\nResultats enregistres dans resultats.json et resultats.csv")
