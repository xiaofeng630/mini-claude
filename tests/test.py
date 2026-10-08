
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.environment import LocalEnvironment


with TemporaryDirectory() as directory:
    env = LocalEnvironment(Path(directory))

    # 1. 测试 pwd：查看当前目录
    print("\n========== 测试 pwd ==========")
    result = env.execute("pwd")
    assert result.returncode == 0
    assert Path(result.output.strip()).resolve() == env.cwd.resolve()

    # 2. 测试 ls -l：查看目录内容
    print("\n========== 测试 ls -l ==========")
    result = env.execute("ls -l")
    assert result.returncode == 0

    # 3. 测试 echo：输出字符串
    print("\n========== 测试 echo ==========")
    result = env.execute("echo hello")
    assert result.returncode == 0
    assert result.output.strip() == "hello"

    # 4. 测试 mkdir：创建文件夹
    print("\n========== 测试 mkdir ==========")
    result = env.execute("mkdir test_folder")
    assert result.returncode == 0
    assert (env.cwd / "test_folder").is_dir()

    # 再执行一次 ls，看看新文件夹
    print("\n========== 再次执行 ls ==========")
    result = env.execute("ls -l")
    assert result.returncode == 0
    assert "test_folder" in result.output

    print("\n所有测试通过！")
