"""Membangun paket ROS 2 ``vision_swerve`` (ament_python) dan mode mandiri.

Catatan konfigurasi: ``vision_swerve/config_lapangan_noir.json`` dipasang sebagai
*package data* ke dalam paket Python (bukan ke ``share/``), karena
``vision_swerve.constants.CONFIG_FILENAME`` meresolusi berkas itu relatif terhadap modul.
Berkas parameter ROS 2 dan launch dipasang ke ``share/vision_swerve/``.
"""

import os
from glob import glob

from setuptools import find_packages, setup

package_name = "vision_swerve"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test", "test.*"]),
    package_data={package_name: ["*.json"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        (os.path.join("share", package_name), ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Robot Vision Maintainer",
    maintainer_email="maintainer@example.com",
    description="Persepsi visi (warna/tumpukan/jarak/proyeksi lantai) untuk robot swerve.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "vision_node = vision_swerve.ros_node:main",
            "vision_standalone = vision_swerve.standalone:main",
        ],
    },
)
