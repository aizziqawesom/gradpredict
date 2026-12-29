"""GradPredict 2.0: user rating of the system (1 to 5 stars).

Ratings are saved in one of two places:

* GitHub (kekal): when Streamlit secrets contain a [github] section, each rating is
  appended to a CSV file on a separate branch of the repository. The branch is not the
  one the app is deployed from, so saving a rating does not restart the app.

      [github]
      token = "github_pat_..."        # fine-grained token, Contents: Read and write
      repo = "pemilik/gradpredict"     # owner/name
      branch = "penilaian"             # created automatically if missing
      path = "penilaian.csv"

* Local file (sementara): without those secrets, ratings go to data/penilaian.csv.
  On Streamlit Community Cloud this file is cleared whenever the app restarts or
  wakes from sleep, so download the CSV regularly or set up the GitHub option.
"""
import base64
import csv
import io
import json
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

COLUMNS = ["masa", "rating", "peranan", "ulasan"]
LOCAL_PATH = Path(__file__).parent / "data" / "penilaian.csv"
MYT = timezone(timedelta(hours=8))
API = "https://api.github.com"


def now_myt():
    return datetime.now(MYT).strftime("%Y-%m-%d %H:%M:%S")


def _to_csv(df, columns=COLUMNS):
    buf = io.StringIO()
    df[columns].to_csv(buf, index=False, quoting=csv.QUOTE_MINIMAL)
    return buf.getvalue()


def _empty(columns=COLUMNS):
    return pd.DataFrame(columns=columns)


def _parse(text, columns=COLUMNS, score="rating"):
    if not text.strip():
        return _empty(columns)
    df = pd.read_csv(io.StringIO(text), dtype={"ulasan": str, "peranan": str}, keep_default_na=False)
    for c in columns:
        if c not in df:
            df[c] = ""
    df[score] = pd.to_numeric(df[score], errors="coerce")
    return df[columns].dropna(subset=[score])


class LocalStore:
    mode = "Fail tempatan (sementara)"
    durable = False

    def __init__(self, path=LOCAL_PATH, columns=COLUMNS, score="rating"):
        self.path, self.columns, self.score = Path(path), columns, score

    def load(self):
        if not self.path.exists():
            return _empty(self.columns)
        return _parse(self.path.read_text(encoding="utf-8"), self.columns, self.score)

    def add(self, row):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists() or self.path.stat().st_size == 0
        with self.path.open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=self.columns)
            if new:
                w.writeheader()
            w.writerow({c: row.get(c, "") for c in self.columns})


class GitHubStore:
    mode = "GitHub (kekal)"
    durable = True

    def __init__(self, token, repo, branch="penilaian", path="penilaian.csv", columns=COLUMNS, score="rating"):
        self.token, self.repo, self.branch, self.path = token, repo, branch, path
        self.columns, self.score = columns, score

    def _call(self, method, url, body=None):
        req = urllib.request.Request(url, method=method,
                                     data=None if body is None else json.dumps(body).encode())
        req.add_header("Authorization", f"Bearer {self.token}")
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        req.add_header("User-Agent", "gradpredict-app")
        if body is not None:
            req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read() or b"{}")

    def _ensure_branch(self):
        try:
            self._call("GET", f"{API}/repos/{self.repo}/branches/{self.branch}")
            return
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
        default = self._call("GET", f"{API}/repos/{self.repo}")["default_branch"]
        sha = self._call("GET", f"{API}/repos/{self.repo}/git/ref/heads/{default}")["object"]["sha"]
        self._call("POST", f"{API}/repos/{self.repo}/git/refs",
                   {"ref": f"refs/heads/{self.branch}", "sha": sha})

    def _get(self):
        try:
            d = self._call("GET", f"{API}/repos/{self.repo}/contents/{self.path}?ref={self.branch}")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "", None
            raise
        return base64.b64decode(d["content"]).decode("utf-8"), d["sha"]

    def load(self):
        try:
            text, _ = self._get()
        except urllib.error.HTTPError as e:
            if e.code == 404:          # branch not created yet
                return _empty(self.columns)
            raise
        return _parse(text, self.columns, self.score)

    def add(self, row):
        self._ensure_branch()
        for _ in range(3):             # retry if another visitor saved at the same moment
            text, sha = self._get()
            df = _parse(text, self.columns, self.score)
            df = pd.concat([df, pd.DataFrame([{c: row.get(c, "") for c in self.columns}])], ignore_index=True)
            body = {"message": f"Rekod baharu {row['masa']}", "branch": self.branch,
                    "content": base64.b64encode(_to_csv(df, self.columns).encode("utf-8")).decode()}
            if sha:
                body["sha"] = sha
            try:
                self._call("PUT", f"{API}/repos/{self.repo}/contents/{self.path}", body)
                return
            except urllib.error.HTTPError as e:
                if e.code not in (409, 422):
                    raise
        raise RuntimeError("Rekod tidak dapat disimpan selepas tiga cubaan.")


def get_store(secrets, local_path=LOCAL_PATH, github_path=None, columns=COLUMNS, score="rating"):
    """Pick the GitHub store when its secrets are complete, otherwise the local file."""
    try:
        g = secrets.get("github", None)
    except Exception:          # no secrets.toml at all
        g = None
    if g and g.get("token") and g.get("repo"):
        return GitHubStore(g["token"], g["repo"], g.get("branch", "penilaian"),
                           github_path or g.get("path", "penilaian.csv"), columns, score)
    return LocalStore(local_path, columns, score)


def summary(df):
    n = int(len(df))
    counts = {k: int((df["rating"] == k).sum()) for k in range(1, 6)}
    avg = float(df["rating"].mean()) if n else None
    return n, avg, counts
