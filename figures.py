"""
Produit les figures et l'exemple detaille utilises dans le rapport :
  - exemple_petit.txt : trace d'une execution sur un graphe de 6 pages
  - figure_comparaison.png : courbe temps classique vs mapreduce
  - figure_complexite.png : illustration O(N^2) vs O(E)
"""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pagerank import generer_graphe, pagerank_classique, pagerank_mapreduce, top


# ---------------------------------------------------------------------------
# 1) Exemple detaille sur un petit graphe (consigne 3.d)
# ---------------------------------------------------------------------------
g = generer_graphe(6, moy_liens_sortants=2, graine=1)
sc_c, it_c = pagerank_classique(g)
sc_m, it_m = pagerank_mapreduce(g)

lignes = []
lignes.append("GRAPHE DU WEB (6 pages) - liste d'adjacence")
lignes.append("=" * 50)
for page, liens in g.items():
    lignes.append(f"  Page {page}  -->  {liens}")
lignes.append("")
lignes.append(f"Convergence atteinte en {it_m} iterations.")
lignes.append("")
lignes.append("SCORES DE PAGERANK (tries du plus important au moins important)")
lignes.append("=" * 50)
lignes.append(f"{'Page':>6} | {'PageRank':>12} | {'% du total':>10}")
lignes.append("-" * 34)
for page, score in sorted(sc_m.items(), key=lambda kv: kv[1], reverse=True):
    lignes.append(f"{page:>6} | {score:>12.6f} | {score*100:>9.2f}%")
lignes.append("-" * 34)
lignes.append(f"{'TOTAL':>6} | {sum(sc_m.values()):>12.6f} | {100.0:>9.2f}%")
lignes.append("")
lignes.append("VERIFICATION : les deux versions donnent le meme classement")
lignes.append("=" * 50)
lignes.append(f"  Classique : {[p for p,_ in top(sc_c,6)]}")
lignes.append(f"  MapReduce : {[p for p,_ in top(sc_m,6)]}")
ecart_max = max(abs(sc_c[p] - sc_m[p]) for p in sc_c)
lignes.append(f"  Ecart numerique maximal entre les deux : {ecart_max:.2e}")

texte = "\n".join(lignes)
with open("exemple_petit.txt", "w") as f:
    f.write(texte)
print(texte)


# ---------------------------------------------------------------------------
# 2) Graphique de comparaison des temps
# ---------------------------------------------------------------------------
with open("resultats.json") as f:
    res = json.load(f)

n_classique = [r["n_pages"] for r in res if r["temps_classique_s"] is not None]
t_classique = [r["temps_classique_s"] for r in res if r["temps_classique_s"] is not None]
n_mr = [r["n_pages"] for r in res]
t_mr = [r["temps_mapreduce_s"] for r in res]

plt.figure(figsize=(8, 5))
plt.plot(n_classique, t_classique, "o-", color="#c0392b",
         label="Classique - matrice dense  O(N²)", linewidth=2, markersize=6)
plt.plot(n_mr, t_mr, "s-", color="#27ae60",
         label="MapReduce - listes d'adjacence  O(E)", linewidth=2, markersize=6)
plt.axhline(25, color="gray", linestyle="--", linewidth=1)
plt.text(n_mr[-1], 26, "timeout = 25 s", ha="right", color="gray", fontsize=9)
plt.xlabel("Nombre de pages web (N)")
plt.ylabel("Temps de calcul (secondes)")
plt.title("PageRank : temps de calcul selon la taille du graphe")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figure_comparaison.png", dpi=130)
print("\nfigure_comparaison.png genere")

# version echelle logarithmique (plus lisible vu l'explosion)
plt.figure(figsize=(8, 5))
plt.plot(n_classique, t_classique, "o-", color="#c0392b",
         label="Classique  O(N²)", linewidth=2, markersize=6)
plt.plot(n_mr, t_mr, "s-", color="#27ae60",
         label="MapReduce  O(E)", linewidth=2, markersize=6)
plt.axhline(25, color="gray", linestyle="--", linewidth=1)
plt.text(n_mr[0], 27, "timeout = 25 s", ha="left", color="gray", fontsize=9)
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Nombre de pages web (N) - echelle log")
plt.ylabel("Temps de calcul (s) - echelle log")
plt.title("PageRank : temps de calcul (echelle logarithmique)")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("figure_comparaison_log.png", dpi=130)
print("figure_comparaison_log.png genere")
