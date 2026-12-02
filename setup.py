from setuptools import find_packages, setup

setup(
    name="us_visa",
    version="1.0.0",
    description="Visa Intelligence MLOps platform for historical US visa classification.",
    python_requires=">=3.11",
    packages=find_packages(exclude=["tests*", "notebooks*"]),
)
