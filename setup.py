"""Setup configuration for RAG-Core."""

from pathlib import Path

from setuptools import find_packages, setup

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

# Read requirements
requirements_file = Path(__file__).parent / "requirements.txt"
requirements = []
if requirements_file.exists():
    requirements = requirements_file.read_text(encoding="utf-8").strip().split("\n")
    requirements = [r.strip() for r in requirements if r.strip() and not r.startswith("#")]

setup(
    name="rag-core",
    version="0.1.0",
    author="Your Organization",
    author_email="your.email@example.com",
    description="A production-ready, modular RAG (Retrieval-Augmented Generation) library",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourorg/rag-core",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.3",
            "pytest-asyncio>=0.21.1",
            "pytest-cov>=4.1.0",
            "black>=23.12.0",
            "ruff>=0.1.9",
            "mypy>=1.8.0",
        ],
        "all": [
            # Include all optional dependencies
            "pytesseract>=0.3.10",
            "easyocr>=1.7.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "rag-core=rag_core.cli:main",
        ],
    },
)
