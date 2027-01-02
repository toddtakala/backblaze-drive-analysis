"""The tests run on made-up data, or on whatever files are at hand, so importing a script must not stop at the data contract.
tests/test_contract.py checks the contract itself."""
import os

os.environ.setdefault("BBREL_BEFORE_CONTRACT", "1")
