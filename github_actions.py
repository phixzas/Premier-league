import requests


REPOSITORY = "phixzas/Premier-league"
WORKFLOW = "retrain.yml"
BRANCH = "main"


def dispatch_retraining(token):
    response = requests.post(
        f"https://api.github.com/repos/{REPOSITORY}/actions/workflows/{WORKFLOW}/dispatches",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        json={"ref": BRANCH},
        timeout=15,
    )
    if response.status_code == 204:
        return
    if response.status_code in {401, 403}:
        raise RuntimeError(
            "GitHub rejected the token. Give it Actions read/write permission "
            "for phixzas/Premier-league."
        )
    response.raise_for_status()
    raise RuntimeError(
        f"GitHub did not start the retraining workflow (HTTP {response.status_code})."
    )
