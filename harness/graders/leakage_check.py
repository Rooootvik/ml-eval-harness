"""Static (AST) checks for two common scikit-learn mistakes.

1. A preprocessor is fitted on data that is not provably training-only.
2. A randomized step has no fixed seed.

The submission is parsed, never imported or executed. The check fails closed:
if it cannot prove that a fit uses training data, it reports a failure.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass

PREPROCESSORS = {
    "StandardScaler", "MinMaxScaler", "MaxAbsScaler", "RobustScaler",
    "QuantileTransformer", "PowerTransformer", "SimpleImputer", "KNNImputer",
    "PCA", "TruncatedSVD", "SelectKBest", "SelectPercentile", "VarianceThreshold",
    "OneHotEncoder", "OrdinalEncoder", "TfidfVectorizer", "CountVectorizer",
}
# sklearn.preprocessing functions that compute statistics from their input.
# Row-wise ones such as normalize() cannot leak and are left out.
FIT_FUNCTIONS = {
    "scale", "minmax_scale", "maxabs_scale", "robust_scale",
    "quantile_transform", "power_transform",
}
SEEDED = {
    "train_test_split", "RandomForestClassifier", "RandomForestRegressor",
    "ExtraTreesClassifier", "GradientBoostingClassifier", "SGDClassifier",
    "MLPClassifier", "MLPRegressor",
}
SPLITTERS_SEEDED_WHEN_SHUFFLED = {"KFold", "StratifiedKFold"}


@dataclass(frozen=True)
class Finding:
    rule: str
    line: int
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


class _Scope(ast.NodeVisitor):
    """Walks one module or function body in source order."""

    def __init__(self, aliases, constants, params, findings, seeds, functions):
        self.functions = functions
        self.aliases = aliases
        self.constants = dict(constants)
        self.params = params
        self.findings = findings
        self.seeds = seeds
        self.train: set[str] = set()
        self.preprocessors: set[str] = set()
        self.split_seen = False

    # -- helpers ---------------------------------------------------------
    def _callee(self, call: ast.Call) -> str:
        name = _name(call.func)
        return self.aliases.get(name, name)

    def _is_fit_function(self, call: ast.Call) -> bool:
        func = call.func
        if isinstance(func, ast.Name):
            return func.id in self.functions
        return (isinstance(func, ast.Attribute) and func.attr in FIT_FUNCTIONS
                and _name(func.value) == "preprocessing")

    def _is_preprocessor(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in self.preprocessors
        if isinstance(node, ast.Call):
            callee = self._callee(node)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "fit":
                return self._is_preprocessor(node.func.value)  # fit returns self
            if callee in PREPROCESSORS:
                return True
            if callee in {"make_pipeline", "Pipeline", "ColumnTransformer"}:
                return any(
                    isinstance(n, ast.Call) and self._callee(n) in PREPROCESSORS
                    for n in ast.walk(node)
                )
        return False

    def _is_train(self, node: ast.AST) -> bool:
        """True only when the expression is visibly built from training data."""
        if isinstance(node, ast.Name):
            return node.id in self.train
        if isinstance(node, (ast.Subscript, ast.Attribute)):
            return self._is_train(node.value)
        if isinstance(node, ast.Call) and self._is_fit_function(node):
            return bool(node.args) and self._is_train(node.args[0])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"transform", "fit_transform"}:
                return bool(node.args) and self._is_train(node.args[0])
            return self._is_train(node.func.value)
        return False

    def _flag(self, rule: str, node: ast.AST, message: str) -> None:
        self.findings.append(Finding(rule, node.lineno, message))

    def _check_seed(self, call: ast.Call, callee: str) -> None:
        kwargs = {k.arg: k.value for k in call.keywords if k.arg}
        shuffle = kwargs.get("shuffle")
        shuffle_off = isinstance(shuffle, ast.Constant) and shuffle.value is False
        if callee == "train_test_split" and shuffle_off:
            return
        if callee in SPLITTERS_SEEDED_WHEN_SHUFFLED:
            if not (isinstance(shuffle, ast.Constant) and shuffle.value is True):
                return
        elif callee not in SEEDED:
            return
        value = kwargs.get("random_state")
        if isinstance(value, ast.Constant) and type(value.value) is int:
            self.seeds.append(value.value)
        elif isinstance(value, ast.Name) and value.id in self.constants:
            self.seeds.append(self.constants[value.id])
        elif not (isinstance(value, ast.Name) and value.id in self.params):
            self._flag("unseeded-randomness", call,
                       f"{callee} needs a fixed integer random_state")

    # -- visitors --------------------------------------------------------
    def visit_AnnAssign(self, node: ast.AnnAssign):
        if node.value is not None:
            self.visit_Assign(ast.copy_location(
                ast.Assign(targets=[node.target], value=node.value), node))

    def visit_AugAssign(self, node: ast.AugAssign):
        self.visit(node.value)
        if not self._is_train(node.value):
            self.train.discard(_name(node.target))

    def visit_FunctionDef(self, node):  # nested scopes are handled separately
        return

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Assign(self, node: ast.Assign):
        self.visit(node.value)
        value = node.value
        targets = node.targets[0]
        names = [t.id for t in ast.walk(targets) if isinstance(t, ast.Name)]
        if isinstance(value, ast.Call) and self._callee(value) == "train_test_split":
            self.train.difference_update(names)
            if isinstance(targets, (ast.Tuple, ast.List)):
                # sklearn returns train, test, train, test, ...
                self.train.update(
                    t.id for t in targets.elts[::2] if isinstance(t, ast.Name)
                )
            return
        is_train = self._is_train(value)
        is_prep = self._is_preprocessor(value)
        for name in names:
            (self.train.add if is_train else self.train.discard)(name)
            (self.preprocessors.add if is_prep else self.preprocessors.discard)(name)
            if isinstance(value, ast.Constant) and type(value.value) is int:
                self.constants[name] = value.value
            else:
                self.constants.pop(name, None)

    def visit_Call(self, node: ast.Call):
        self.generic_visit(node)
        callee = self._callee(node)
        self._check_seed(node, callee)
        if callee == "train_test_split":
            self.split_seen = True
        func = node.func
        if self._is_fit_function(node):
            data = node.args[0] if node.args else None
            if not self.split_seen:
                self._flag("fit-before-split", node,
                           f"{_name(func)}() runs before train_test_split")
            elif data is None or not self._is_train(data):
                self._flag("fit-on-non-train-data", node,
                           f"{_name(func)}() input is not a training split")
        if (
            isinstance(func, ast.Attribute)
            and func.attr in {"fit", "fit_transform"}
            and self._is_preprocessor(func.value)
        ):
            data = node.args[0] if node.args else next(
                (k.value for k in node.keywords if k.arg == "X"), None
            )
            if not self.split_seen:
                self._flag("fit-before-split", node,
                           f"preprocessor .{func.attr}() runs before train_test_split")
            elif data is None or not self._is_train(data):
                self._flag("fit-on-non-train-data", node,
                           f"preprocessor .{func.attr}() input is not a training split")


def check_source(source: str) -> tuple[list[Finding], list[int]]:
    """Return (findings, seeds) for one Python source file."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        line = getattr(exc, "lineno", None) or 0
        return [Finding("unparseable", line, f"could not parse submission: {exc}")], []

    aliases = {
        a.asname: a.name.rsplit(".", 1)[-1]
        for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
        for a in n.names if a.asname
    }
    fit_functions = {
        a.asname or a.name
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.module == "sklearn.preprocessing"
        for a in n.names if a.name in FIT_FUNCTIONS
    }
    constants = {
        t.id: n.value.value
        for n in tree.body
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
        and type(n.value.value) is int
        for t in n.targets if isinstance(t, ast.Name)
    }
    findings: list[Finding] = []
    seeds: list[int] = []
    shared: set[str] = set()
    functions = [
        n for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    for scope_node in [tree, *functions]:
        params = set()
        if scope_node is not tree:
            args = scope_node.args
            params = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
        scope = _Scope(aliases, constants, params, findings, seeds, fit_functions)
        scope.preprocessors.update(shared - params)
        for statement in scope_node.body:
            scope.visit(statement)
        if scope_node is tree:
            shared = set(scope.preprocessors)

    # Deleting the split must not be a way to pass.
    if not any(
        isinstance(n, ast.Call)
        and aliases.get(_name(n.func), _name(n.func)) == "train_test_split"
        for n in ast.walk(tree)
    ):
        findings.append(Finding("no-split", 0, "no train_test_split call found"))
    return sorted(findings, key=lambda f: (f.line, f.rule)), sorted(set(seeds))
