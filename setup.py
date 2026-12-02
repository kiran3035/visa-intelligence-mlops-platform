from setuptools import find_packages, setup

setup(
    name="us_visa",
    version="1.0.0",
    description=(
        "Visa Intelligence MLOps platform. Original project by Bappy Ahmed; "
        "this distribution is maintained by Kiran Kumar Reddy."
    ),
    author="Kiran Kumar Reddy",
    python_requires=">=3.11",
    packages=find_packages(exclude=["tests*", "notebooks*"]),
)
