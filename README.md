# history-map

This branch holds one file, `commit-map.tsv`, and is not part of the code history.

`quant-research` is published from a private repository by rewriting its history (paths that are
not published are removed, internal host names are replaced, author identities are merged).
Rewriting changes every commit hash. Research records written before publication
(`code_hash`, `spec_hash` and commit references in `campaign.yaml`, result files, reports and
closure notes) still carry the old hashes.

`commit-map.tsv` maps each old hash to the hash of the same commit in this repository:

| column | meaning |
|---|---|
| `old_hash` | full hash in the private source repository |
| `new_hash` | full hash on `main` here, or `(removed)` if the commit only touched unpublished paths |

Records usually store a 7-character prefix; match it against the start of `old_hash`, e.g.

```bash
git fetch origin history-map
git show FETCH_HEAD:commit-map.tsv | grep '^85a7140'
```
