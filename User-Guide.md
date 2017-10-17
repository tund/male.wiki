This merely lists out all models we are having at the moment. Of course, we should have a better documentation.

* Generalized Linear Models w/o TensorFlow
* Bernoulli-Bernoulli (Binary-Binary) Restricted Boltzmann Machines w/o TensorFlow
* Kernel Stochastic Gradient Descent
* Fourier Online Gradient Descent
* Reparameterized Random Features
* Kernel Mixture Models
* Variational AutoEncoder in Keras
* Generative Adversarial Nets (1D, 2D and Generic)
* Distributions: Uniform, Gaussian, Mixture

# Add *male* to `$PYTHONPATH`:
* Windows: `set PYTHONPATH=%PYTHONPATH%;C:\Users\tund\opt\male` where `C:\Users\tund\opt\male` is the path to the *male* directory for example.
* Linux: `export PYTHONPATH="$PYTHONPATH;C:\Users\tund\opt\male"`.

# Tuning hyperparameters

* Turn on catching exceptions while searching for optimal hyperparameters by passing `catch_exception=True` argument to `Model()`.

# Tricks

* rsync: `rsync -auv --exclude .idea --exclude .git male_srbm/* tund@gandalf-1.it.deakin.edu.au:/home/tund/project/models/sRBM/male_srbm`