"""AST-check that new signals and drawer methods are present in the screens."""
import ast

WANT_SIGNALS = {"nav_requested", "mode_changed"}
WANT_METHODS = {"_open_burger_menu", "_close_drawer", "_on_drawer_item",
                "_on_drawer_mode", "sync_mode", "resizeEvent"}

files = [
    "bamboo/screens/species_list.py",
    "bamboo/screens/register.py",
]

all_ok = True
for fname in files:
    src = open(fname, encoding="utf-8").read()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        # collect top-level assignments (signals)
        assigns = set()
        for child in node.body:
            if isinstance(child, ast.Assign):
                for t in child.targets:
                    if isinstance(t, ast.Name):
                        assigns.add(t.id)
        # collect method names
        methods = {n.name for n in ast.walk(node) if isinstance(n, ast.FunctionDef)}
        missing_sigs = WANT_SIGNALS - assigns
        missing_meth = WANT_METHODS - methods
        status = "OK" if not missing_sigs and not missing_meth else "MISSING"
        if status != "OK":
            all_ok = False
        print(f"{fname} -> {node.name}: {status}")
        if missing_sigs:
            print(f"  missing signals: {missing_sigs}")
        if missing_meth:
            print(f"  missing methods: {missing_meth}")

print("\nAll OK" if all_ok else "\nSome issues found")
