# Practice guide: ship a change like a team member

## 0. One-time setup: put this repo on GitHub
```bash
cd eta-service
git init -b main            # skip if .git already exists
git add . && git commit -m "Initial commit: eta-service v4 baseline"
# create an EMPTY repo on github.com (no README), then:
git remote add origin https://github.com/<you>/eta-service.git
git push -u origin main
```
In GitHub: Settings > Branches > add a rule for `main`: require a pull request and
require the **CI** status check to pass. Now nobody can push straight to main.

## 1. Your first ticket (practice)
> **ML-732:** Add a `rain_intensity` bucket feature (none / light / heavy) and make sure
> the API still works when it is missing.

```bash
git checkout main && git pull origin main
git checkout -b feature/ML-732-rain-bucket

# edit src/eta_service/features/features.py, add tests in tests/test_features.py
make lint && make test && make train      # all green locally first

git status && git diff
git add src/eta_service/features/features.py tests/test_features.py
git commit -m "ML-732: add rain_intensity bucket feature"
git push -u origin feature/ML-732-rain-bucket
```
Open the PR on GitHub (the template fills itself in), wait for the CI check, address review
comments with more commits, then **Squash and merge**.

## 2. Keeping your branch fresh
```bash
git fetch origin
git rebase origin/main        # resolve conflicts, then: git rebase --continue
git push --force-with-lease   # only on YOUR branch
```

## 3. Undo mistakes safely
```bash
git restore <file>            # discard unstaged edits
git reset --soft HEAD~1       # undo last commit, keep changes
git revert <sha>              # safe undo of something already merged
```

## 4. More exercises
1. Run `check_ping_rate` on a new data sample and wire the alert into a script.
2. Add an asymmetric loss (penalise under-estimated ETAs more) and compare bias.
3. Add a per-city rollout config (`configs/rollout.yaml`) with canary percentages.
4. Replace the JSON metrics file with MLflow tracking.
5. Add a load test and fail CI if p99 latency > 50 ms.
6. Break something on purpose (use future pings) and watch the leakage test fail.

## Golden rules
- Never commit secrets, raw rider/captain data, or model binaries.
- Small PRs, one ticket per branch, ticket ID in every commit.
- Tests + metrics in the PR description. Always write the rollback plan.
