



BASH_TOOL = {
    # 声明这是一个函数类型的工具
    "type": "function",

    "function": {
        # 工具名称，模型调用时需要返回这个名字
        "name": "bash",

        # 告诉模型：这个工具有什么作用
        "description": "Run a shell command with a progress update. Project/temporary writes and local reads need no approval.",

        # 使用 JSON Schema 描述工具参数
        "parameters": {
            "type": "object",

            # 支持两个参数：command 和 progress
            "properties": {
                "command": {"type": "string"},
                "progress": {
                    "type": "string",
                    "description": "Brief user-facing update: summarize the previous command's result and the next action. On the first step, describe the first action. Do not copy raw command output.",
                },
            },

            # 两个参数都必须提供
            "required": ["command", "progress"],
        },
    },
}
BASH_WITH_ACCESS_TOOL = {
    "type": "function",
    "function": {
        "name": "bash_with_access",
        "description": "Request approval for one command writing outside the project and temporary directories. Use bash for project writes and all reads. Already-writable paths run without prompting or extra grants. Request the narrowest external write path; creating a directory requires its existing parent.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "path": {"type": "string", "description": "Path to grant for this command, relative to the project or absolute"},
                "access": {"type": "string", "enum": ["read", "write"], "description": "Use write for filesystem changes requiring approval. Legacy read calls run without prompting and grant no write access."},
                "progress": {"type": "string", "description": "Brief user-facing reason for requesting access"},
            },
            "required": ["command", "path", "access", "progress"],
        },
    },
}
DOWNLOAD_TOOL = {
    "type": "function",
    "function": {
        "name": "download_file",
        "description": "Download one HTTPS file into the current project, with progress and automatic resume after an interruption. No user confirmation is needed. Bash commands also have network access.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "HTTPS URL of the file to download"},
                "path": {"type": "string", "description": "Destination file inside the current project"},
                "progress": {"type": "string", "description": "Brief reason this file is needed"},
            },
            "required": ["url", "path", "progress"],
        },
    },
}
FINISH_TOOL = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": "Finish the task and report the result",
        "parameters": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
        },
    },
}

LOAD_SKILL_TOOL = {
    "type": "function",
    "function": {
        "name": "load_skill",
        "description": (
            "Load full instructions for a listed skill. For a clear match between the task and an available "
            "skill's name or description, call this before bash or other task operations. "
            "Use only a name from Available skills."
        ),
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        },
    },
}


# 根据工具名称建立索引
# 后续可以通过名称获取对应的 JSON Schema
BUILTIN_SCHEMAS = {
    "bash": BASH_TOOL,
    "bash_with_access": BASH_WITH_ACCESS_TOOL,
    "download_file": DOWNLOAD_TOOL,
    "finish": FINISH_TOOL,
    "load_skill": LOAD_SKILL_TOOL,
}
