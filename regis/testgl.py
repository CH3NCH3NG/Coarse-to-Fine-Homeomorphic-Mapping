import glfw
from OpenGL.GL import *

# 初始化 GLFW
if not glfw.init():
    raise Exception("GLFW 初始化失败")

# 创建一个隐藏的窗口（我们只用它来获取 OpenGL 信息）
glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 2)
glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)

window = glfw.create_window(640, 480, "Check OpenGL", None, None)
if not window:
    glfw.terminate()
    raise Exception("无法创建 OpenGL 上下文，说明不支持 OpenGL。")

glfw.make_context_current(window)

# 获取 OpenGL 信息
version = glGetString(GL_VERSION)
vendor = glGetString(GL_VENDOR)
renderer = glGetString(GL_RENDERER)

print("OpenGL 版本:", version.decode())
print("OpenGL 厂商:", vendor.decode())
print("OpenGL 渲染器:", renderer.decode())

# 清理资源
glfw.terminate()