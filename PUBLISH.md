# Publishing this release (GitHub + Zenodo DOI)

The release tree is `release_public/setloss-colregs-marl/`. The raw eval dumps
are in `release_public/data_archive.zip` (for Zenodo, not GitHub).

## 0. Review before you push (2 min)
- Skim the tree; confirm no API keys, tokens, absolute local paths, or unrelated
  projects are included (this release is a curated subset, RHSSI/drafts excluded).
- Fill the TODO placeholders: author name/affiliation/ORCID in `LICENSE`,
  `CITATION.cff`, `.zenodo.json`. (If the paper is under double-blind review,
  you may keep the repo private until acceptance, then make it public — reviewers
  can still be given an anonymized link if the journal supports it.)

## 1. Create the GitHub repo and push
```bash
cd release_public/setloss-colregs-marl
git init -b main
git add .
git commit -m "SetLoss: code, configs, eval/analysis, distilled results"
# create an EMPTY repo named setloss-colregs-marl on github.com/qf-f first, then:
git remote add origin https://github.com/qf-f/setloss-colregs-marl.git
git push -u origin main
```
(Or with the GitHub CLI: `gh repo create qf-f/setloss-colregs-marl --public --source=. --push`.)

## 2. Mint a Zenodo DOI (archives a citable snapshot)
1. Sign in at https://zenodo.org with your GitHub account.
2. Zenodo → **GitHub** tab → flip the switch **ON** for `qf-f/setloss-colregs-marl`.
3. On GitHub, create a release/tag (e.g. `v1.0.0`): Releases → Draft a new release.
   Zenodo automatically archives that tag and issues a DOI.
4. Upload `data_archive.zip` as an additional file to that Zenodo record (Edit →
   add file) so the raw per-episode eval dumps are archived alongside the code.
5. Copy the DOI (looks like `10.5281/zenodo.XXXXXXX`) into `CITATION.cff`,
   `.zenodo.json`, and the paper's Data Availability statement.

## 3. Update the paper
Paste the text in `DATA_AVAILABILITY.md` into the manuscript, with the real
GitHub URL and Zenodo DOI.
