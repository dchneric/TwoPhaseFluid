// Minimal OpenGL 4.3 core loader + WGL context creation (no external deps).
#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <GL/gl.h>
#include <cstddef>
#include <string>

typedef char GLchar;
typedef ptrdiff_t GLsizeiptr;
typedef ptrdiff_t GLintptr;
typedef unsigned long long GLuint64;
typedef long long GLint64;
typedef struct __GLsync* GLsync;

#define GL_COMPUTE_SHADER 0x91B9
#define GL_VERTEX_SHADER 0x8B31
#define GL_FRAGMENT_SHADER 0x8B30
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_INFO_LOG_LENGTH 0x8B84
#define GL_SHADER_STORAGE_BUFFER 0x90D2
#define GL_UNIFORM_BUFFER 0x8A11
#define GL_ARRAY_BUFFER 0x8892
#define GL_PIXEL_UNPACK_BUFFER 0x88EC
#define GL_COPY_READ_BUFFER 0x8F36
#define GL_COPY_WRITE_BUFFER 0x8F37
#define GL_STATIC_DRAW 0x88E4
#define GL_DYNAMIC_DRAW 0x88E8
#define GL_DYNAMIC_READ 0x88E9
#define GL_STREAM_READ 0x88E1
#define GL_DYNAMIC_COPY 0x88EA
#define GL_STATIC_COPY 0x88E6
#define GL_MAP_READ_BIT 0x0001
#define GL_TIMEOUT_EXPIRED 0x911B
#define GL_DISPATCH_INDIRECT_BUFFER 0x90EE
#define GL_COMMAND_BARRIER_BIT 0x00000040
#define GL_STREAM_DRAW 0x88E0
#define GL_SHADER_STORAGE_BARRIER_BIT 0x00002000
#define GL_UNIFORM_BARRIER_BIT 0x00000004
#define GL_BUFFER_UPDATE_BARRIER_BIT 0x00000200
#define GL_TEXTURE_UPDATE_BARRIER_BIT 0x00000100
#define GL_PIXEL_BUFFER_BARRIER_BIT 0x00000080
#define GL_ALL_BARRIER_BITS 0xFFFFFFFF
#define GL_FRAMEBUFFER 0x8D40
#define GL_READ_FRAMEBUFFER 0x8CA8
#define GL_DRAW_FRAMEBUFFER 0x8CA9
#define GL_COLOR_ATTACHMENT0 0x8CE0
#define GL_FRAMEBUFFER_COMPLETE 0x8CD5
#define GL_TEXTURE0 0x84C0
#define GL_R32F 0x822E
#define GL_RGBA16F 0x881A
#define GL_HALF_FLOAT 0x140B
#define GL_CLAMP_TO_EDGE 0x812F
#define GL_TIME_ELAPSED 0x88BF
#define GL_TIMESTAMP 0x8E28
#define GL_QUERY_RESULT 0x8866
#define GL_QUERY_RESULT_AVAILABLE 0x8867
#define GL_MAX_COMPUTE_SHARED_MEMORY_SIZE 0x8262
#define GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS 0x90EB
#define GL_MAX_SHADER_STORAGE_BLOCK_SIZE 0x90DE
#define GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS 0x90DB
#define GL_SYNC_GPU_COMMANDS_COMPLETE 0x9117
#define GL_SYNC_FLUSH_COMMANDS_BIT 0x00000001
#define GL_MAJOR_VERSION 0x821B
#define GL_MINOR_VERSION 0x821C
#define GL_FRAMEBUFFER_SRGB 0x8DB9
#define GL_TEXTURE_3D 0x806F
#define GL_TEXTURE_WRAP_R 0x8072

#define TP_GL_FUNCS(X) \
  X(GLuint, glCreateShader, (GLenum)) \
  X(void, glShaderSource, (GLuint, GLsizei, const GLchar* const*, const GLint*)) \
  X(void, glCompileShader, (GLuint)) \
  X(void, glGetShaderiv, (GLuint, GLenum, GLint*)) \
  X(void, glGetShaderInfoLog, (GLuint, GLsizei, GLsizei*, GLchar*)) \
  X(void, glDeleteShader, (GLuint)) \
  X(GLuint, glCreateProgram, (void)) \
  X(void, glAttachShader, (GLuint, GLuint)) \
  X(void, glLinkProgram, (GLuint)) \
  X(void, glGetProgramiv, (GLuint, GLenum, GLint*)) \
  X(void, glGetProgramInfoLog, (GLuint, GLsizei, GLsizei*, GLchar*)) \
  X(void, glDeleteProgram, (GLuint)) \
  X(void, glUseProgram, (GLuint)) \
  X(GLint, glGetUniformLocation, (GLuint, const GLchar*)) \
  X(void, glUniform1i, (GLint, GLint)) \
  X(void, glUniform2i, (GLint, GLint, GLint)) \
  X(void, glUniform1f, (GLint, GLfloat)) \
  X(void, glUniform2f, (GLint, GLfloat, GLfloat)) \
  X(void, glUniform3f, (GLint, GLfloat, GLfloat, GLfloat)) \
  X(void, glUniform4f, (GLint, GLfloat, GLfloat, GLfloat, GLfloat)) \
  X(void, glUniform3fv, (GLint, GLsizei, const GLfloat*)) \
  X(void, glUniformMatrix3fv, (GLint, GLsizei, GLboolean, const GLfloat*)) \
  X(void, glGenBuffers, (GLsizei, GLuint*)) \
  X(void, glDeleteBuffers, (GLsizei, const GLuint*)) \
  X(void, glBindBuffer, (GLenum, GLuint)) \
  X(void, glBufferData, (GLenum, GLsizeiptr, const void*, GLenum)) \
  X(void, glBufferSubData, (GLenum, GLintptr, GLsizeiptr, const void*)) \
  X(void, glGetBufferSubData, (GLenum, GLintptr, GLsizeiptr, void*)) \
  X(void, glBindBufferBase, (GLenum, GLuint, GLuint)) \
  X(void, glCopyBufferSubData, (GLenum, GLenum, GLintptr, GLintptr, GLsizeiptr)) \
  X(void, glDispatchCompute, (GLuint, GLuint, GLuint)) \
  X(void, glMemoryBarrier, (GLbitfield)) \
  X(void, glGenVertexArrays, (GLsizei, GLuint*)) \
  X(void, glBindVertexArray, (GLuint)) \
  X(void, glDeleteVertexArrays, (GLsizei, const GLuint*)) \
  X(void, glEnableVertexAttribArray, (GLuint)) \
  X(void, glVertexAttribPointer, (GLuint, GLint, GLenum, GLboolean, GLsizei, const void*)) \
  X(void, glGenFramebuffers, (GLsizei, GLuint*)) \
  X(void, glDeleteFramebuffers, (GLsizei, const GLuint*)) \
  X(void, glBindFramebuffer, (GLenum, GLuint)) \
  X(void, glFramebufferTexture2D, (GLenum, GLenum, GLenum, GLuint, GLint)) \
  X(GLenum, glCheckFramebufferStatus, (GLenum)) \
  X(void, glBlitFramebuffer, (GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum)) \
  X(void, glActiveTexture, (GLenum)) \
  X(void, glGenQueries, (GLsizei, GLuint*)) \
  X(void, glDeleteQueries, (GLsizei, const GLuint*)) \
  X(void, glQueryCounter, (GLuint, GLenum)) \
  X(void, glGetQueryObjectui64v, (GLuint, GLenum, GLuint64*)) \
  X(void, glGetQueryObjectiv, (GLuint, GLenum, GLint*)) \
  X(GLsync, glFenceSync, (GLenum, GLbitfield)) \
  X(GLenum, glClientWaitSync, (GLsync, GLbitfield, GLuint64)) \
  X(void, glDeleteSync, (GLsync)) \
  X(void*, glMapBufferRange, (GLenum, GLintptr, GLsizeiptr, GLbitfield)) \
  X(GLboolean, glUnmapBuffer, (GLenum)) \
  X(void, glDispatchComputeIndirect, (GLintptr)) \
  X(void, glTexImage3D, (GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*)) \
  X(void, glTexSubImage3D, (GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLenum, const void*))

#define TP_GL_DECL(ret, name, args) typedef ret(APIENTRY* PFN_tp_##name) args; extern PFN_tp_##name name;
TP_GL_FUNCS(TP_GL_DECL)
#undef TP_GL_DECL

// Loads the function pointers (needs a current context). Returns false if any is missing.
bool loadGLFunctions(std::string* missing = nullptr);
// Creates a core 4.3 context on the window's DC and makes it current.
HGLRC createGLContext(HDC dc, bool vsync);
// Creates a hidden window + 4.3 context and makes it current on this thread.
bool createHiddenGLContext();
void destroyHiddenGLContext();
const char* glRendererString();
// Compiles a shader program; on failure returns 0 and fills log.
GLuint compileProgram(const std::string& vs, const std::string& fs, std::string* log);
GLuint compileCompute(const std::string& cs, std::string* log);
// GLSL source of shaders/<name> (e.g. "raytrace.frag"). The build embeds every shader in the
// executable as an RCDATA resource named SH_<NAME> (dots become underscores), so a released exe
// needs no files beside it. If extraDir is given, a file there wins (for editing shaders without
// rebuilding); without the resource, shaders\ next to the exe or one folder up is searched.
// Returns "" if the shader is found nowhere.
std::string loadShaderSource(const std::string& name, const std::string& extraDir = "");
