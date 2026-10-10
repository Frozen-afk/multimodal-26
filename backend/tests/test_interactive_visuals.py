import pytest
from app import visuals


def test_all_component_specs_and_adversarial_drafts_are_checked():
    visuals.demo()


@pytest.mark.parametrize("expression", ["__import__('os')", "x.real", "[x][0]", "lambda: 1", "secret + 1"])
def test_visual_expressions_cannot_execute_code_or_access_unknown_data(expression):
    with pytest.raises(visuals.VisualInvalid):
        visuals.compile_expr(expression, {"x"})


def test_interactive_readouts_are_computed_from_the_approved_tree():
    tree = visuals.compile_expr("2 * k + 1", {"k"})
    assert visuals.evaluate(tree, {"k": 2}) == 5
    assert visuals.evaluate(tree, {"k": 4}) == 9
