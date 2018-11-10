# Package Design
* Models are designed to adapt the architecture of [scikit-learn](http://scikit-learn.org/). They follow the developer guideline of scikit-learn, refer to [http://scikit-learn.org/stable/developers/contributing.html](http://scikit-learn.org/stable/developers/contributing.html)
* Testing: 

# Version control
### IMPORTANT
* Globally configure git to use your username: `git config --global user.email <your_email>`

* Locally configure git to use your username: `git config user.email <your_email>`

* In your **earliest convenience**, you should pull all updates from **remote `master`** branch into your **local developing** (`abc`) branch.

a. Switch to *local* `master` branch: `git checkout master`

b. Pull updates from  *remote* `master` to your *local* `master`: `git pull`

c. Switch back to *local* `abc` branch: `git checkout abc`

d. Update changes from *local* `master` to *local* `abc` branch: `git rebase master`

If you have some work that has not committed in the `abc` branch, you should:
- Before step (a) above, in `abc` branch, stash all changes: `git stash`
- After step (d) above, in `abc` branch, recover changes that you are developing in `abc` branch: `git stash pop`

e. Update the *remote* `abc` branch: `git push -f origin abc` (-f: force update)

***

**Some git tips**
- Show current **local** branch: `git branch`
- Show all branches including local and remote: `git branch -a`
- Create a branch to develop: `git checkout -b <your_name>_<branch_name>`, e.g., `git checkout -b tund_rbm`: create branch *rbm* for developer *tund*
- Show the current status (current branch, changed files, added files, unstaged files...): `git status`
- Show the commit history: `git log`
- Add alls for commiting: `git add *`
- Commit: `git commit -m "commit message here"`
- Push a commit: `git push origin <branch_name>`
- Switch to a branch: `git checkout <branch_name>`

1.1. Get changes from `master` branch into `abc` branch
```python
git checkout abc
git rebase master
```
1.2. Switch (detach HEAD) to a commit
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
1.7. Show *beautiful* logs
```
git log --graph --decorate --all –oneline
```
1.8. Create and apply patch
```
git diff <branch_name2> <branch_name1> -- <../path/to/file> > output.patch
git checkout <branch_name2>
git apply output.patch
```
If this fails to create new files or directories, try using *pycharm* or using *git.exe* in Windows.

1.8 List all tags and checkout a tag
```
git tag
git checkout tags/<tag_name>
```
1.9 Synchronize branch list
```
git fetch -p
```
1.10 Configs
```
git config --global core.fileMode false  # ignore file mode
git config --global core.autocrlf true  # autoset line ending
```

### Create a new repository (for Admins)
```
go to organization page to create a repository
git clone <https://..../repo>
git remote add base <https://..../base..>
git fetch base master
git merge base/master
```
***

# Models
* `fit()` function must return the model itself (`self`), to accommodate the `Pipeline` architecture in `scikit-learn`.

# Callbacks
* Everything stored in `batch_logs` will be accumulated in `epoch_logs` at `on_epoch_end()` function of `BaseLogger` callback.

# TensorFlow Models
* Every **_Variable_**, **_Operator_** should be created in `_build_model()` function. If not, it will significantly slow down the program.

# Naming variables
* input data: _x_
* input labels: _y_
* training data: _x_train_, _y_train_
* validation data: _x_valid_, _y_valid_
* testing data: _x_test_, _y_test_
* number of classes: _num_classes_
* number of latent variables: _num_latent_
* number of hidden variables: _num_hidden_

# How to add a new tiny data for demo
1. Convert to `numpy` array if the data is in different format.
2. Subsample a tiny set from your dataset:
Considering two following cases:
  * If your data `(X, y)` is not split into 2 parts: training set and testing set. Use [StratifiedShuffleSplit](http://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedShuffleSplit.html) to take 600 samples for training 
 and 100 for testing with preservation of the percentage of samples of each class.
```
from sklearn.model_selection import StratifiedShuffleSplit
train_idx, test_idx = next(StratifiedShuffleSplit(n_splits=1, train_size=600, test_size=100, random_state=6789).split(X, y))
X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]
```

  * If your data `(X, y)` is already split into 2 parts: `(X_train, y_train)` and `(X_test, y_test)`. You can use `subsample() ` function below to get a subset of each part.
_n_samples_:  number of samples that you want
_random_state_: by default, the value is set to 6789 (`male\build\lib\male\configs\common.py:random_seed()`)

```
from sklearn.model_selection import StratifiedShuffleSplit
def subsample(X, y, n_samples, random_state=6789):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=n_samples, random_state=random_state)
    for _, test_index in sss.split(X_test, y_test):
        X_sub, y_sub = X[test_index], y[test_index]
    return X_sub, y_sub

# For example:
X_train, y_train = subsample(X_train, y_train, 600)
X_test, y_test = subsample(X_test, y_test, 100)
```

3. Save as LIBSVM format to 2 files: `<dataset_name>_train.libsvm` and `<dataset_name>_test.libsvm`.
```
from sklearn.datasets import dump_svmlight_file
dump_svmlight_file(X_train, y_train, "data/<dataset_name>_train.libsvm")
dump_svmlight_file(X_test, y_test, "data/<dataset_name>_test.libsvm")
```

4. Upload them to the server by using `male\build\lib\male\utils\data_utils.py:scp_file()`. See your files [here](http://prada-research.net/demo/datasets/).
5. Write a function in `demo.py` to load them, following `male\build\lib\male\datasets\demo.py:load_mnist()`
6. Create a test by adding a function similar to `male\tests\male\models\test_datasets.py:test_<dataset_name>()`

# Python 2 and Python 3
[http://python-future.org/compatible_idioms.html](http://python-future.org/compatible_idioms.html)

# Testing
* Unit testing: Most pull requests require unit tests. We use pytest: run `pytest tests/` in command line. To run specific unit tests, call pytest individually, e.g., `pytest tests/test_callbacks.py`. Submit the pull request whenever you’re ready. You can also submit an incomplete pull request to get intermediate feedback.
* upload demo datasets to the server: `python male/male/utils/data_utils.py <path_to_file>`
* naming convention of demo data: `mnist_train.libsvm`, `mnist_test.libsvm` => MNIST training and testing data in LIBSVM format
* Good tutorial is : https://albumentations.readthedocs.io/en/latest/writing_tests.html

# Docker
* View images: `docker images`
* Pull images: `docker pull <image_name>`

# Python
* `@classmethod`: These methods can be called both on an instance OR on the class (in both cases, the class object will be passed as the first argument) (ref: [http://stackoverflow.com/questions/10586787/when-should-i-use-classmethod-and-when-def-methodself](http://stackoverflow.com/questions/10586787/when-should-i-use-classmethod-and-when-def-methodself))

# Quick fix
```
git checkout -b quickfix
git add *
git commit -m "Fix ..."
git push
Go to Github and create pull request
```