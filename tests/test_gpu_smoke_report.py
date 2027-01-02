"""Tests for scripts/gpu_smoke_report.py."""

import pytest

from scripts import gpu_smoke_report as smoke_report

pytestmark = pytest.mark.smoke


def test_a_teardown_error_after_a_skip_is_a_failure(tmp_path):
    """JUnit writes both elements for such a case; reading it as skipped hides the error."""
    xml = tmp_path / "smoke.xml"
    xml.write_text(
        '<testsuite><testcase classname="tests.ops.test_x" name="test_a">'
        '<skipped message="no sm90"/><error message="teardown leaked"/>'
        "</testcase></testsuite>"
    )
    (result,) = smoke_report.parse_test_xml(str(xml))
    assert result["outcome"] == "failed"
    assert "| - | test_a | teardown leaked |" in smoke_report.generate_report([result], "smoke")


def test_an_empty_failure_message_reports_the_first_text_line(tmp_path):
    xml = tmp_path / "smoke.xml"
    xml.write_text(
        '<testsuite><testcase classname="tests.ops.test_x" name="test_a">'
        '<failure message="">\n  AssertionError: x | y\nmore</failure>'
        "</testcase></testsuite>"
    )
    (result,) = smoke_report.parse_test_xml(str(xml))
    assert "| - | test_a | AssertionError: x \\| y |" in smoke_report.generate_report(
        [result], "smoke"
    )


@pytest.mark.parametrize("outcomes", [[], ["skipped"]])
def test_a_run_in_which_no_test_passed_is_not_a_pass(outcomes):
    results = [
        {"outcome": o, "op": None, "name": "a", "nodeid": "a", "failure_message": None}
        for o in outcomes
    ]
    report = smoke_report.generate_report(results, "smoke")
    assert "No test passed" in report and smoke_report._PASS not in report
