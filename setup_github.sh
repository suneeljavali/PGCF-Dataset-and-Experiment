#!/bin/bash
# ════════════════════════════════════════════════════════════════
#  PGCF — GitHub Setup Script
#
#  BEFORE RUNNING:
#    1. https://github.com/settings/tokens → Generate new token (classic)
#    2. Tick "repo" scope → Generate → Copy token
#    3. Fill in your username and token below
# ════════════════════════════════════════════════════════════════

GITHUB_USER="YOUR_GITHUB_USERNAME"   # ← CHANGE THIS
GITHUB_TOKEN="YOUR_GITHUB_TOKEN"     # ← CHANGE THIS
REPO_NAME="PGCF"
REPO_DESC="PGCF: Part-Graph Consistency Framework for Occlusion-Robust RGB-Thermal Human Detection — IJIES 2026"

echo "════════════════════════════════════════════════"
echo " PGCF GitHub Setup"
echo "════════════════════════════════════════════════"

git init
git add .
git commit -m "Initial commit: PGCF codebase + CMSVD dataset builder — IJIES 2026"

HTTP_CODE=$(curl -s -o /tmp/github_resp.json -w "%{http_code}" \
  -H "Authorization: token ${GITHUB_TOKEN}" \
  -H "Accept: application/vnd.github.v3+json" \
  -d "{\"name\":\"${REPO_NAME}\",\"description\":\"${REPO_DESC}\",\"private\":false}" \
  https://api.github.com/user/repos)

if [ "$HTTP_CODE" -eq 201 ]; then
  echo "✓ Repository created"
elif [ "$HTTP_CODE" -eq 422 ]; then
  echo "ℹ Repository already exists — pushing"
else
  echo "✗ Error (HTTP $HTTP_CODE)"; cat /tmp/github_resp.json; exit 1
fi

git remote remove origin 2>/dev/null || true
git remote add origin "https://${GITHUB_USER}:${GITHUB_TOKEN}@github.com/${GITHUB_USER}/${REPO_NAME}.git"
git branch -M main
git push -u origin main || { echo "✗ Push failed"; exit 1; }

git tag -a "v1.0-ijies2026" -m "Version submitted with IJIES 2026 paper"
git push origin "v1.0-ijies2026"

REPO_URL="https://github.com/${GITHUB_USER}/${REPO_NAME}"
echo ""
echo "════════════════════════════════════════════════"
echo "  SUCCESS!"
echo ""
echo "  GitHub URL (use in paper):"
echo "  ${REPO_URL}"
echo ""
echo "  Data Availability section text:"
echo "  Code and CMSVD dataset builder: ${REPO_URL}"
echo "  KAIST: https://soonminhwang.github.io/rgbt-ped-detection/"
echo "  LLVIP:  https://bupt-ai-cz.github.io/LLVIP/"
echo "════════════════════════════════════════════════"
