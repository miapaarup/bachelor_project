"""All methods, each in its own module with the same interface:

    NAME                              display name
    predict(post, theta, X_test)      -> a predictive distribution (see predictive.py)

To add a method: create a module here and add it to METHODS.
"""
from . import assla, hmc, laplace, plugin, ssla

METHODS = {
    "plugin": plugin,
    "laplace": laplace,
    "assla": assla,
    "ssla": ssla,
    "hmc": hmc,
}
