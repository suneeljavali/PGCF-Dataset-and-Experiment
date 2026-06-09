from setuptools import setup, find_packages

setup(
    name="pgcf",
    version="1.0.0",
    author="Suneel J S, Dileep M R",
    description="Part-Graph Consistency Framework for Occlusion-Robust RGB-T Human Detection",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/YOUR_USERNAME/PGCF",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[line.strip() for line in open("requirements.txt")
                      if line.strip() and not line.startswith("#")],
)
