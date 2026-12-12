"""serve-ladder step 4: the English guard. Everything step 4 publishes is written in English: the names of its files,
the names in its code, its strings, its comments, and what its settings hold. This program refuses a French word in
any of them.

What is read: every file of this folder (step4_remedies/) and of its sub-folders, but the vendored folder
vllm_v0.34.0/ (a copy of vLLM's own file, left as it is) and any __pycache__ (no source there); and the settings
files given (step 4's, as make_step4_settings.py writes them).
  - a file's path from this folder: every word of it;
  - a Python file: every name of its code (variables, functions, classes, arguments, attributes, imports), every
    string (docstrings and byte strings too) and every comment;
  - a JSON file: every key and every string;
  - any other file: its whole text.
What is a French word: a letter that is not an ASCII letter (an accent), or a word of the closed list FRENCH below
(words seen in the project's French names and notes, plus the commonest French words that English does not have).
A word is a run of letters; a name is cut at its capitals, digits and underscores (step4_size_2 gives step, size).
The list is closed: a French word it does not hold passes. It guards against the known names coming back, not
against every French sentence.

The exceptions (EXCEPTIONS) are a closed list, each one written by hand with its reason: exact texts the code must
spell as they are. The list is empty. An exception holds for strings and comments of the files it names, never for
a name of the code nor for a file's name.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B check_english.py [<settings file> ...]
Prints one line per French word found (file, line, where, the word, the text around it); exit code 0 when there is
none, 1 otherwise. launch_remedies.prepare() calls french_in() and refuses to launch on any; the freeze of step 4's
code runs this program first.
"""
import ast
import io
import json
import os
import re
import sys
import tokenize

HERE = os.path.dirname(os.path.abspath(__file__))
VENDORED = "vllm_v0.34.0"
WORD = re.compile(r"[A-Za-z]+")
CAPITAL = re.compile(r"(?<=[a-z])(?=[A-Z])")
NOT_ASCII_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)

# the closed list: lower case, without accents (an accent is refused by itself). Words English has too are left out
# (journal, lent, premier, tout, pour, pendant, encore, tableau, bloc, dossier, verifier...): the guard must not
# refuse English
FRENCH = frozenset("""
    remede remedes marche palier paliers reglage reglages essai essais mesure mesures sonde sondes gel etat etats
    justesse lancer lancement lecture lectures regle regles classement taille tailles enquete enquetes memes entree
    entrees refus morceau morceaux moteur moteurs seul seule seuls arret arrets processeur processeurs carte cartes
    chemin chemins rapide rapides empreinte empreintes modele modeles journaux copie publique publiques passe prix
    fichier fichiers resultat resultats calcul calculs relecture relectures revue revues charte depense depenses
    liste listes controle controles temoin temoins fiabilite rodage hybride deploye banc noyau attente groupee
    validite fois nombre reponds ailleurs chronometre chaque aussitot dans partage partages sachant deux trois
    quatre cinq dernier derniere nouveau nouvelle ancien ancienne anciens mauvais vrai vraie oui les des une sont
    sur avec sans que qui cette ces moins tres etre avoir fait faire tous toute toutes comme mais donc entre chez
    depuis avant apres sous contre selon aussi alors ainsi puis ici leur leurs notre votre elle elles nous vous
    quand cela ceci celui celle aucun aucune autre autres seulement toujours jamais deja ecrit ecrire lire relu
    relire verifie verificateur relecteur gele figer fige figes noms valeur valeurs chiffre chiffres mots texte
    textes ligne lignes colonne colonnes reponse reponses requete requetes jeton jetons serveur serveurs routeur
    conteneur conteneurs recherche sortir ouvrir ferme fermee ouverte coupure panne pannes defaut defauts gagnant
    gagnante perdu perdue deuxieme troisieme
    """.split())

# the closed list of exceptions: {file from this folder (or "<settings>" for a settings file): [(exact text, why)]}
OWN_LISTS = ("FRENCH", "EXCEPTIONS")
EXCEPTIONS = {"<settings>": []}


def words(text):
    """The words of a text, in lower case: runs of ASCII letters, cut at a capital that follows a small letter."""
    return [w.lower() for run in WORD.findall(text) for w in CAPITAL.split(run)]


def french(text, allowed=()):
    """The French words of a text (each once, in order), once the exact texts allowed are taken out of it: a letter
    that is not an ASCII letter comes back as itself."""
    for exact in allowed:
        text = text.replace(exact, " ")
    found = []
    for hit in [m.group(0) for m in NOT_ASCII_LETTER.finditer(text) if ord(m.group(0)) > 127] + [
            w for w in words(text) if w in FRENCH]:
        if hit not in found:
            found.append(hit)
    return found


def _around(text):
    return " ".join(text.split())[:70]


def python_hits(source, allowed):
    """[(line, where, word, text)] for a Python source: its names (no exception), its strings and its comments."""
    hits = []
    tree = ast.parse(source)
    own = set()  # the strings of this guard's own lists, when it reads itself
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in OWN_LISTS for t in node.targets):
            own.update(id(n) for n in ast.walk(node) if isinstance(n, ast.Constant))
    guard = any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FRENCH" for t in n.targets)
                for n in tree.body)
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        for attr in ("id", "attr", "arg", "name", "asname", "module"):
            value = getattr(node, attr, None)
            if isinstance(value, str):
                hits += [(line, "name", w, value) for w in french(value)]
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            for value in node.names:
                hits += [(line, "name", w, value) for w in french(value)]
        if isinstance(node, ast.Constant) and isinstance(node.value, bytes):  # its ASCII letters, as a string's
            node.value = node.value.decode("ascii", "replace")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and not (guard and id(node) in own):
            hits += [(line, "string", w, _around(node.value)) for w in french(node.value, allowed)]
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            hits += [(tok.start[0], "comment", w, _around(tok.string)) for w in french(tok.string, allowed)]
    return sorted(set(hits))


def json_hits(text, allowed):
    """[(0, where, word, text)] for a JSON document: its keys and its strings."""
    hits = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                hits.extend((0, "key", w, _around(k)) for w in french(k, allowed))
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            hits.extend((0, "string", w, _around(x)) for w in french(x, allowed))
    walk(json.loads(text))
    return sorted(set(hits))


def file_hits(path, name, allowed):
    """[(line, where, word, text)] for one file: its name (no exception), then its content by its kind."""
    hits = [(0, "file name", w, name) for w in french(name)]
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError) as e:
        return hits + [(0, "file", type(e).__name__, "cannot be read as text")]
    try:
        if name.endswith(".py"):
            return hits + python_hits(text, allowed)
        if name.endswith(".json"):
            return hits + json_hits(text, allowed)
    except (SyntaxError, ValueError, tokenize.TokenError) as e:
        return hits + [(0, "file", type(e).__name__, "cannot be parsed: its whole text is read")] + [
            (0, "text", w, "") for w in french(text, allowed)]
    return hits + [(0, "text", w, "") for w in french(text, allowed)]


def french_in(folder=HERE, settings=()):
    """Every French word found in step 4's folder and in the settings files given, as lines of text; an empty list
    when there is none."""
    out = []
    for d, dirs, files in os.walk(folder):
        dirs[:] = sorted(x for x in dirs if not (d == folder and x == VENDORED) and x != "__pycache__")
        for f in sorted(files):
            path = os.path.join(d, f)
            name = os.path.relpath(path, folder).replace(os.sep, "/")
            allowed = [exact for exact, _ in EXCEPTIONS.get(name, [])]
            out += ["%s:%d: %s: %s (%s)" % (name, line, where, word, text)
                    for line, where, word, text in file_hits(path, name, allowed)]
    for path in settings:
        allowed = [exact for exact, _ in EXCEPTIONS["<settings>"]]
        out += ["%s:%d: %s: %s (%s)" % (path, line, where, word, text)
                for line, where, word, text in file_hits(path, os.path.basename(path), allowed)]
    return out


def main(argv):
    found = french_in(HERE, argv)
    for line in found:
        print(line)
    print("%d French words found in %s%s" % (len(found), HERE, " and %d settings files" % len(argv) if argv else ""))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
