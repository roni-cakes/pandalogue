"""Packaging settings for pandalogue (used to build and upload to PyPI)."""

from pathlib import Path

from setuptools import find_packages, setup

long_description = (Path(__file__).parent / "README.md").read_text(encoding="utf-8")

setup(
    name="pandalogue",
    version="0.1.0",  # keep the same as __version__ in pandalogue/__init__.py
    description="Turn a table of data into a short summary in plain English.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Marc Ahron C. Alfar, Mark Jay Macaya, Maria Taboclaon, Mc Lloyd Murillo",
    url="https://github.com/roni-cakes/pandalogue",
    license="MIT",
    packages=find_packages(exclude=["tests", "tests.*"]),
    install_requires=["numpy>=1.22", "pandas>=2.0"],
    python_requires=">=3.9",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3 :: Only",
        "Intended Audience :: Education",
        "Topic :: Scientific/Engineering :: Information Analysis",
    ],
)
