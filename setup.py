from setuptools import setup, find_packages

with open('README.md') as f:
    readme = f.read()

with open('LICENSE') as f:
    license = f.read()

setup(
    name='marc',
    version='0.1.0',
    description='Multi Agent Refined-Construction',
    long_description=readme,
    author='Sachal Malick',
    author_email='sachalmalick@gmail.com',
    url='https://github.com/sachalmalick/transq-interp',
    license=license,
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    entry_points={
        'console_scripts': [
        ]
    },
    install_requires=[
    ]
)