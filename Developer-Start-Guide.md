# 1. Version control
1.1. Get changes from `master` branch into `abc` branch
```python
git checkout abc
git rebase master
```
1.2. Checkout (detach HEAD) to a commit
```
git checkout <commit_hash_code>
```
1.3. Reset source code to HEAD (undo all changes)
```
git reset --hard HEAD
```
1.4. Reset source code to a commit
```
git reset --hard <commit_hash_code>
```
1.5. Squash several commits into a single commit using interactive rebase
```
git rebase -i HEAD~10
```
1.6. Delete local and remote branches
```
"git branch -d <branch_name>" or "git branch -D <branch_name>"
git push origin --delete <branch_name>
```
***

# 2. Callbacks
2.1. Everything stored in `batch_logs` will be accumulated in `epoch_logs` at `on_epoch_end()` function of `BaseLogger` callback.
