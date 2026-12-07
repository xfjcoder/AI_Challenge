"""Test of the contact search (needs ground_truth:=true): ContactSearchPolicy aimed at the same
deliberately wrong port poses as PerturbPolicy, so trials pair one-to-one with that sweep.

Method resolution order: PerturbPolicy (injects the error) -> DataCollectPolicy (records) ->
ContactSearchPolicy (controls) -> QualPolicy.
"""

from aic_example_policies.ros.ContactSearchPolicy import ContactSearchPolicy
from aic_example_policies.ros.PerturbPolicy import PerturbPolicy


class SearchPerturbPolicy(PerturbPolicy, ContactSearchPolicy):
    pass
