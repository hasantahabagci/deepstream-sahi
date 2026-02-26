"""
File: setup.py
Description: Packaging metadata and installation rules for the deepstream ROS2 package.
Author: Hasan Taha Bagci
"""

from glob import glob
import os

from setuptools import find_packages, setup


package_name = "deepstream"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            [os.path.join("resource", package_name)],
        ),
        (os.path.join("share", package_name), ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Hasan Taha Bagci",
    maintainer_email="bagcih21@itu.edu.tr",
    author="Hasan Taha Bagci",
    author_email="bagcih21@itu.edu.tr",
    description="ROS2 DeepStream package with base and SAHI modes.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "deepstream_node = deepstream.node:main",
        ],
    },
)
