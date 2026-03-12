"""
Legacy training entrypoint.

Prefer running: `python -m ml.pipelines.train --dataset-dir dataset/train`
"""

from ml.pipelines.train import main


if __name__ == "__main__":
    main()