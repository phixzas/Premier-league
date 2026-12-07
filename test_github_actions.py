import unittest
from unittest.mock import Mock, patch

from github_actions import dispatch_retraining


class GitHubActionsTests(unittest.TestCase):
    @patch("github_actions.requests.post")
    def test_dispatches_retraining_on_main(self, post):
        post.return_value = Mock(status_code=204)

        dispatch_retraining("test-token")

        args, kwargs = post.call_args
        self.assertIn("/actions/workflows/retrain.yml/dispatches", args[0])
        self.assertEqual(kwargs["json"], {"ref": "main"})
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-token")
        self.assertEqual(kwargs["timeout"], 15)

    @patch("github_actions.requests.post")
    def test_reports_missing_workflow_permissions(self, post):
        post.return_value = Mock(status_code=403)

        with self.assertRaisesRegex(RuntimeError, "Actions read/write permission"):
            dispatch_retraining("test-token")


if __name__ == "__main__":
    unittest.main()
