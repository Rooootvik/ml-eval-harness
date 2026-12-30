import contextlib
import io
import json
import unittest

from harness.graders.leakage_check import check_source
from harness.runner import ROOT, main, run

EXAMPLES = ROOT / "tasks" / "sample_tabular_split" / "examples"
HEADER = """
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
"""


def rules(body):
    return [f.rule for f in check_source(HEADER + body)[0]]


class RunnerTests(unittest.TestCase):
    def test_reference_solution_passes(self):
        report = run("sample_tabular_split")
        self.assertTrue(report["passed"], report["findings"])
        self.assertEqual(report["seed"], 42)
        self.assertIsNone(report["tokens"])

    def test_leaky_example_fails(self):
        report = run("sample_tabular_split", EXAMPLES / "leaky_scaler.py")
        self.assertEqual([f["rule"] for f in report["findings"]], ["fit-before-split"])

    def test_unseeded_example_fails(self):
        report = run("sample_tabular_split", EXAMPLES / "unseeded_split.py")
        self.assertEqual([f["rule"] for f in report["findings"]], ["unseeded-randomness"])

    def test_exit_codes(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["--task", "sample_tabular_split"]), 0)
        self.assertTrue(json.loads(out.getvalue())["passed"])
        bad = str(EXAMPLES / "leaky_scaler.py")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--task", "sample_tabular_split", "--submission", bad]), 1)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["--task", "missing"]), 2)


class EvasionTests(unittest.TestCase):
    split = "a, b = train_test_split(X, random_state=0)\n"

    def test_fit_on_full_data_after_split(self):
        self.assertEqual(rules(self.split + "StandardScaler().fit(X)"), ["fit-on-non-train-data"])

    def test_fit_on_test_split(self):
        self.assertEqual(rules(self.split + "StandardScaler().fit(b)"), ["fit-on-non-train-data"])

    def test_import_alias(self):
        body = ("from sklearn.preprocessing import StandardScaler as Z\n"
                "z = Z()\nz.fit(X)\n" + self.split)
        self.assertIn("fit-before-split", rules(body))

    def test_pipeline_fitted_on_everything(self):
        body = ("from sklearn.pipeline import make_pipeline\n"
                "p = make_pipeline(StandardScaler(), model)\np.fit(X, y)\n" + self.split)
        self.assertIn("fit-before-split", rules(body))

    def test_reassigned_train_name(self):
        body = self.split + "a = X\nStandardScaler().fit(a)"
        self.assertEqual(rules(body), ["fit-on-non-train-data"])

    def test_module_level_scaler_used_in_function(self):
        body = "s = StandardScaler()\ndef f(X):\n    s.fit(X)\n" + self.split
        self.assertIn("fit-before-split", rules(body))

    def test_annotated_assignment(self):
        body = "s: object = StandardScaler()\ns.fit(X)\n" + self.split
        self.assertIn("fit-before-split", rules(body))

    def test_augmented_train_data(self):
        body = self.split + "a += X\nStandardScaler().fit(a)"
        self.assertEqual(rules(body), ["fit-on-non-train-data"])

    def test_refit_after_chained_fit(self):
        body = self.split + "s = StandardScaler().fit(a)\ns.fit(X)"
        self.assertEqual(rules(body), ["fit-on-non-train-data"])

    def test_function_style_scaling_before_split(self):
        body = "from sklearn.preprocessing import scale\nX = scale(X)\n" + self.split
        self.assertEqual(rules(body), ["fit-before-split"])

    def test_function_style_scaling_on_test_split(self):
        body = ("from sklearn import preprocessing\n" + self.split
                + "preprocessing.minmax_scale(b)")
        self.assertEqual(rules(body), ["fit-on-non-train-data"])

    def test_unrelated_function_named_scale(self):
        self.assertEqual(rules("from mylib import scale\nscale(X)\n" + self.split), [])

    def test_stateless_normalizer_allowed_before_split(self):
        body = ("from sklearn.preprocessing import Normalizer\n"
                "X = Normalizer().fit_transform(X)\n" + self.split)
        self.assertEqual(rules(body), [])

    def test_none_seed(self):
        self.assertEqual(rules("a, b = train_test_split(X, random_state=None)"),
                         ["unseeded-randomness"])

    def test_removing_the_split(self):
        self.assertIn("no-split", rules("print(1.0)"))

    def test_syntax_error(self):
        self.assertEqual(check_source("def (")[0][0].rule, "unparseable")

    def test_clean_function_with_seed_parameter(self):
        body = ("def f(X, seed):\n"
                "    a, b = train_test_split(X, random_state=seed)\n"
                "    s = StandardScaler().fit(a)\n"
                "    return s.transform(b)\n")
        self.assertEqual(rules(body), [])


if __name__ == "__main__":
    unittest.main()
