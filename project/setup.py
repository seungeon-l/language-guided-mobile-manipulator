import os
from glob import glob
from setuptools import setup

package_name = 'project'

setup(
    name=package_name,
    version='0.2.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'reference_images'), glob('reference_images/*.*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ubuntu',
    maintainer_email='ubuntu@todo.todo',
    description='Scan zones, plan with Gemini, run the actions on a JetRover.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'llm = project.llm:main',
            'scan = project.scan:main',
            'try_action = project.try_action:main',
        ],
    },
)
