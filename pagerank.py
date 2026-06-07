"""
============================================================================
 TP MapReduce - Calcul du PageRank d'un graphe du web Groupe 7
============================================================================
Ce module contient DEUX implementations du PageRank :

  1. pagerank_classique()  -> approche "single execution" :
        on construit la matrice de transition DENSE (N x N) et on fait
        une multiplication matrice-vecteur a chaque iteration.
        Cout : O(N^2) en temps ET en memoire  ->  n'echelle pas.

  2. pagerank_mapreduce()  -> approche distribuable :
        on travaille sur les LISTES D'ADJACENCE (les liens reels).
        Le calcul est decoupe en 3 phases MAP -> SHUFFLE -> REDUCE.
        Cout : O(E) par iteration (E = nombre de liens)  ->  echelle.

L'objet de comparaison du TP (consigne 2) est mesure dans benchmark.py.
============================================================================
"""

import time
import random
from collections import defaultdict


# ---------------------------------------------------------------------------
# 0) GENERATION D'UN GRAPHE DU WEB
# ---------------------------------------------------------------------------
def generer_graphe(n_pages, moy_liens_sortants=4, graine=42):
    """
    Nous construison un graphe oriente qui imite un graphe du web :
      - n_pages noeuds (= pages web), numerotes de 0 a n_pages-1
      - chaque page a quelques liens sortants vers d'autres pages
    Et on retourne un dict { page : [liste des pages pointees] }.
    """
    rng = random.Random(graine)
    graphe = {}
    for page in range(n_pages):
        nb = max(1, int(rng.gauss(moy_liens_sortants, 1.5)))
        cibles = set()
        while len(cibles) < min(nb, n_pages - 1):
            c = rng.randrange(n_pages)
            if c != page:
                cibles.add(c)
        graphe[page] = sorted(cibles)
    return graphe


# ---------------------------------------------------------------------------
# 1) VERSION CLASSIQUE  ->  matrice de transition DENSE  (O(N^2))
# ---------------------------------------------------------------------------
def pagerank_classique(graphe, d=0.85, max_iter=100, eps=1.0e-8, deadline=None):
    """
    PageRank "naif" par matrice dense.
    On materialise une matrice M de taille N x N (toutes les cases, meme
    les zeros). C'est cette materialisation qui coute O(N^2) en memoire
    et fait exploser le temps de calcul quand N grandit.

    deadline : instant (time.perf_counter()) au-dela duquel on s'arrete en
    levant TimeoutError. Mecanisme de timeout compatible Windows/Mac/Linux
    (on n'utilise pas signal.SIGALRM, indisponible sous Windows).
    """
    n = len(graphe)
    pages = list(graphe.keys())
    index = {p: i for i, p in enumerate(pages)}

    # Matrice de transition dense N x N (TOUTES les cases sont stockees)
    M = [[0.0] * n for _ in range(n)]
    for src, liens in graphe.items():
        i = index[src]
        if liens:
            part = 1.0 / len(liens)
            for dst in liens:
                M[index[dst]][i] += part
        else:
            # page "puits" (sans lien sortant) : on repartit sur tout le monde
            for j in range(n):
                M[j][i] += 1.0 / n

    # Vecteur de rang initial uniforme
    rang = [1.0 / n] * n
    base = (1.0 - d) / n

    iterations = 0
    for _ in range(max_iter):
        iterations += 1
        nouveau = [0.0] * n
        # Multiplication matrice-vecteur : c'est le coeur en O(N^2)
        for r in range(n):
            # controle de timeout (toutes les 128 lignes pour limiter le cout)
            if deadline is not None and (r & 127) == 0 and time.perf_counter() > deadline:
                raise TimeoutError("version classique : timeout depasse")
            s = 0.0
            ligne = M[r]
            for c in range(n):
                s += ligne[c] * rang[c]
            nouveau[r] = base + d * s
        # test de convergence
        delta = sum(abs(nouveau[i] - rang[i]) for i in range(n))
        rang = nouveau
        if delta < eps:
            break

    return {pages[i]: rang[i] for i in range(n)}, iterations


# ---------------------------------------------------------------------------
# 2) VERSION MAPREDUCE  ->  listes d'adjacence  (O(E))
# ---------------------------------------------------------------------------
# On ecrit explicitement les 3 phases pour que ce soit limpide dans le
# rapport et la video : MAP, SHUFFLE (tri/regroupement par cle), REDUCE.

def phase_map(noeud_etat):
    """
    MAPPER.
    Entree  : (page, (rang_courant, liste_liens_sortants))
    Sortie  : liste de couples (cle, valeur) :
        - pour CHAQUE lien sortant page->voisin :
              (voisin, ('contrib', rang_courant / nb_liens))
          => la page distribue son rang a parts egales a ses voisins
        - on re-emet aussi la structure du graphe pour la garder :
              (page, ('liens', liste_liens_sortants))
    """
    page, (rang, liens) = noeud_etat
    sorties = []
    sorties.append((page, ('liens', liens)))         # on preserve le graphe
    if liens:
        contribution = rang / len(liens)
        for voisin in liens:
            sorties.append((voisin, ('contrib', contribution)))
    else:
        # page puits : signalee a part, son rang sera redistribue globalement
        sorties.append(('__puits__', ('contrib', rang)))
    return sorties


def phase_shuffle(toutes_les_sorties):
    """
    SHUFFLE.
    Regroupe toutes les valeurs par cle (c'est ce que fait le framework
    entre Map et Reduce sur un vrai cluster : tri + regroupement).
    Entree : iterable de (cle, valeur)
    Sortie : dict { cle : [valeur, valeur, ...] }
    """
    groupes = defaultdict(list)
    for cle, valeur in toutes_les_sorties:
        groupes[cle].append(valeur)
    return groupes


def phase_reduce(cle, valeurs, d, n, masse_puits):
    """
    REDUCER.
    Pour une page donnee, on additionne toutes les contributions recues
    et on applique la formule du PageRank :
        PR(p) = (1-d)/n + d * ( somme_contributions + masse_puits/n )
    On renvoie aussi la liste des liens (recuperee via la cle 'liens')
    pour pouvoir relancer l'iteration suivante.
    """
    somme_contrib = 0.0
    liens = []
    for typ, val in valeurs:
        if typ == 'contrib':
            somme_contrib += val
        elif typ == 'liens':
            liens = val
    nouveau_rang = (1.0 - d) / n + d * (somme_contrib + masse_puits / n)
    return cle, (nouveau_rang, liens)


def pagerank_mapreduce(graphe, d=0.85, max_iter=100, eps=1.0e-8):
    """
    PageRank via le schema MAP -> SHUFFLE -> REDUCE, repete jusqu'a
    convergence. Ne manipule QUE les liens existants : cout O(E).
    """
    n = len(graphe)
    # etat = { page : (rang, liens) }
    etat = {page: (1.0 / n, liens) for page, liens in graphe.items()}

    iterations = 0
    for _ in range(max_iter):
        iterations += 1

        # ----- MAP : applique phase_map a chaque noeud -----
        # (sur un vrai cluster, cette boucle est repartie sur les machines)
        emissions = []
        for noeud_etat in etat.items():
            emissions.extend(phase_map(noeud_etat))

        # ----- SHUFFLE : regroupement par cle -----
        groupes = phase_shuffle(emissions)

        # masse de rang detenue par les pages puits (sans lien sortant),
        # a redistribuer uniformement sur tout le graphe
        groupes.pop('__puits__', None)
        masse_puits = 0.0
        for page, (rang, liens) in etat.items():
            if not liens:
                masse_puits += rang

        # ----- REDUCE : agrege les contributions par page -----
        nouvel_etat = {}
        for cle, valeurs in groupes.items():
            if cle == '__puits__':
                continue
            page, donnees = phase_reduce(cle, valeurs, d, n, masse_puits)
            nouvel_etat[page] = donnees

        # une page sans aucune contribution recue garde quand meme sa base
        for page, (rang, liens) in etat.items():
            if page not in nouvel_etat:
                nouvel_etat[page] = ((1.0 - d) / n + d * (masse_puits / n), liens)

        # ----- convergence -----
        delta = sum(abs(nouvel_etat[p][0] - etat[p][0]) for p in etat)
        etat = nouvel_etat
        if delta < eps:
            break

    return {page: etat[page][0] for page in etat}, iterations


# ---------------------------------------------------------------------------
# petit utilitaire d'affichage
# ---------------------------------------------------------------------------
def top(scores, k=5):
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]


if __name__ == "__main__":
    # demo rapide sur un mini graphe pour verifier que tout fonctionne
    g = generer_graphe(6, moy_liens_sortants=2, graine=1)
    print("Graphe :", g)
    sc_c, it_c = pagerank_classique(g)
    sc_m, it_m = pagerank_mapreduce(g)
    print("Classique  iterations =", it_c, " top =", top(sc_c, 3))
    print("MapReduce  iterations =", it_m, " top =", top(sc_m, 3))
    print("Somme des rangs (classique) =", round(sum(sc_c.values()), 6))
    print("Somme des rangs (mapreduce) =", round(sum(sc_m.values()), 6))
