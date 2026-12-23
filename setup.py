"""Package the two source trees and pinned model configuration without copying them."""

from setuptools import find_namespace_packages, find_packages, setup

setup(
    packages=find_packages("src")
    + find_namespace_packages("third_party/mapanything", include=["mapanything", "mapanything.*"])
    + ["room_recon.configs"],
    package_dir={
        "": "src",
        "mapanything": "third_party/mapanything/mapanything",
        "room_recon.configs": "configs/mapanything",
    },
    include_package_data=False,
)
