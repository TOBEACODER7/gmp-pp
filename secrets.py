
from typing import Literal


SecretType = Literal[
    "single_change",
    "single_removal",
    "group_change",
    "group_removal",
    "couple_change",
    "couple_swap",
    "couple_change_removal",
    "distribution_removal",
    "distribution_change",
    "group_distribution_removal",
    "group_distribution_change",
]
