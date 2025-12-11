from setuptools import setup, find_packages

setup(
    name="ride-assignment",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "pandas",
        "numpy",
        "folium",
        "openpyxl",
        "geopy",
    ],
    entry_points={
        "console_scripts": [
            "ride-assign=ride_assignment.__main__:main",
        ]
    },
    description="Ride assignment optimizer with visualization",
    author="",
)
