import glfw

if not glfw.init():
    raise Exception("GLFW 初始化失败")

# 设置 OpenGL 上下文版本（尝试兼容更多设备）
glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 2)
glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)

window = glfw.create_window(800, 600, "Test Window", None, None)
if not window:
    glfw.terminate()
    raise Exception("创建窗口失败（可能是 OpenGL 不支持或无图形环境）")

print("窗口创建成功！")
glfw.terminate()