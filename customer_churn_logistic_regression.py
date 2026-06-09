"""Backward-compatible training command.

The deployment app expects model.pkl to contain the estimator and every
preprocessing object needed at inference time. This script delegates to the
canonical training command in train_model.py.
"""

from train_model import main


if __name__ == "__main__":
    main()
