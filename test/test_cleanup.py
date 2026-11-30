# Copyright 2026 Abderahmane Benali
# Licensed under the Apache License, Version 2.0

import asyncio
import os
from pathlib import Path
import subprocess

import pytest

from colcon_mem.executor import mem


ROOT = Path(__file__).resolve().parents[1]


def _package(workspace, name, cmake, dependency=''):
    package = workspace / 'src' / name
    package.mkdir(parents=True)
    (package / 'package.xml').write_text(
        '<?xml version="1.0"?>\n'
        '<package format="3">'
        f'<name>{name}</name><version>0.0.0</version>'
        '<description>Test package</description>'
        '<maintainer email="test@example.com">Test</maintainer>'
        '<license>Apache-2.0</license>'
        f'{dependency}<export><build_type>cmake</build_type></export>'
        '</package>\n')
    (package / 'CMakeLists.txt').write_text(cmake)
    return package


@pytest.fixture
def workspace(tmp_path):
    provider = _package(
        tmp_path, 'provider',
        'cmake_minimum_required(VERSION 3.16)\n'
        'project(provider C)\n'
        'add_library(provider SHARED provider.c)\n'
        'install(TARGETS provider DESTINATION lib)\n'
        'install(FILES providerConfig.cmake '
        'DESTINATION share/provider/cmake)\n')
    (provider / 'provider.c').write_text('int value(void) { return 42; }\n')
    (provider / 'providerConfig.cmake').write_text(
        'set(PROVIDER_LIB '
        '"${CMAKE_CURRENT_LIST_DIR}/../../../lib/libprovider.so")\n')
    _package(
        tmp_path, 'consumer',
        'cmake_minimum_required(VERSION 3.16)\n'
        'project(consumer C)\n'
        'if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/'
        '../../build/provider/CMakeCache.txt")\n'
        '  message(FATAL_ERROR "provider build was not cleaned")\n'
        'endif()\n'
        'find_package(provider CONFIG REQUIRED)\n'
        'add_executable(consumer main.c)\n'
        'target_link_libraries(consumer "${PROVIDER_LIB}")\n'
        'install(TARGETS consumer DESTINATION bin)\n',
        '<build_depend>provider</build_depend>')
    (tmp_path / 'src' / 'consumer' / 'main.c').write_text(
        'int value(void); int main(void) { return value() != 42; }\n')
    return tmp_path


def _build(workspace, *arguments):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    env['COLCON_HOME'] = str(workspace / 'colcon-home')
    return subprocess.run(
        ['colcon', 'build', '--executor', 'mem', '--merge-install',
         *arguments],
        cwd=str(workspace), env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def test_cleanup_before_downstream_and_preserves_colcon_metadata(workspace):
    result = _build(
        workspace, '--memory-clean-build',
        '--memory-clean-exclude', 'consumer',
        '--cmake-args', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON')
    assert result.returncode == 0, result.stdout
    provider = workspace / 'build' / 'provider'
    assert not (provider / 'CMakeCache.txt').exists()
    assert (provider / 'compile_commands.json').is_file()
    assert (provider / 'colcon_build.rc').read_text().strip() == '0'
    assert (workspace / 'build' / 'compile_commands.json').is_file()
    commands = (workspace / 'build' / 'compile_commands.json').read_text()
    assert 'provider.c' in commands
    assert (workspace / 'build' / 'consumer' / 'CMakeCache.txt').is_file()
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = str(workspace / 'install' / 'lib')
    result = subprocess.run(
        [str(workspace / 'install' / 'bin' / 'consumer')], env=env)
    assert result.returncode == 0


@pytest.mark.parametrize('arguments, message', [
    (['--symlink-install'], '--symlink-install'),
    (['--cmake-target', 'clean'], 'default CMake install target'),
])
def test_unsafe_build_modes_are_rejected(workspace, arguments, message):
    result = _build(workspace, '--memory-clean-build', *arguments)
    assert result.returncode != 0
    assert message in result.stdout
    assert not (workspace / 'build' / 'provider' / 'colcon_build.rc').exists()


def test_failed_package_is_not_cleaned(workspace):
    (workspace / 'src' / 'provider' / 'provider.c').write_text('invalid C\n')
    result = _build(workspace, '--memory-clean-build')
    assert result.returncode != 0
    assert (workspace / 'build' / 'provider' / 'CMakeCache.txt').is_file()
    assert not (workspace / 'build' / 'consumer' / 'CMakeCache.txt').exists()


def test_cleanup_is_disabled_by_default(workspace):
    result = _build(workspace, '--packages-select', 'provider')
    assert result.returncode == 0, result.stdout
    assert (workspace / 'build' / 'provider' / 'CMakeCache.txt').is_file()


def test_cleanup_with_status_handler(workspace):
    cmake_file = workspace / 'src' / 'provider' / 'CMakeLists.txt'
    with cmake_file.open('a') as cmake:
        cmake.write('execute_process(COMMAND ${CMAKE_COMMAND} -E sleep 0.5)\n')
    result = _build(
        workspace, '--packages-select', 'provider', '--memory-clean-build',
        '--event-handlers', 'status+')
    assert result.returncode == 0, result.stdout
    assert "Exception in event handler extension 'status'" not in result.stdout
    assert 'AttributeError' not in result.stdout
    assert not (workspace / 'build' / 'provider' / 'CMakeCache.txt').exists()


def test_cmake_package_without_install_is_not_cleaned(tmp_path):
    _package(
        tmp_path, 'no_install',
        'cmake_minimum_required(VERSION 3.16)\n'
        'project(no_install C)\n'
        'add_custom_target(example ALL '
        'COMMAND ${CMAKE_COMMAND} -E echo hello)\n')
    result = _build(tmp_path, '--memory-clean-build')
    assert result.returncode == 0, result.stdout
    assert (tmp_path / 'build' / 'no_install' / 'CMakeCache.txt').is_file()
    assert 'no install target' in result.stdout


def test_cleanup_error_fails_job_and_keeps_build_dir(tmp_path, monkeypatch):
    class Task:
        def set_context(self, *, context):
            pass

        async def __call__(self):
            return 0

    class Args:
        build_base = str(tmp_path)

    class Context:
        args = Args()
        pkg = type('Package', (), {'type': 'python'})()

    class Job:
        task_context = Context()
        returncode = None
        identifier = 'example'

    def fail(_path):
        raise OSError('cleanup failed')

    monkeypatch.setattr(mem.shutil, 'rmtree', fail)
    with pytest.raises(OSError, match='cleanup failed'):
        asyncio.run(mem.CleaningTask(Task(), Job())())
    assert tmp_path.is_dir()


def test_missing_package_build_dir_needs_no_cleanup(tmp_path):
    class Task:
        async def __call__(self):
            return 0

    class Args:
        build_base = str(tmp_path / 'missing')

    class Context:
        args = Args()

    class Job:
        task_context = Context()
        returncode = None

    assert asyncio.run(mem.CleaningTask(Task(), Job())()) == 0
