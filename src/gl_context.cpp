#include "gl_context.h"
#include <cctype>
#include <fstream>
#include <mutex>
#include <sstream>

static std::string readWholeFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary); if (!f) return "";
  std::stringstream ss; ss << f.rdbuf(); return ss.str();
}

std::string loadShaderSource(const std::string& name, const std::string& extraDir) {
  if (!extraDir.empty()) { std::string s = readWholeFile(extraDir + "\\" + name); if (!s.empty()) return s; }
  std::string res = "SH_";
  for (char c : name) res += c == '.' ? '_' : (char)std::toupper((unsigned char)c);
  if (HRSRC r = FindResourceA(nullptr, res.c_str(), MAKEINTRESOURCEA(10) /* RT_RCDATA */))
    if (HGLOBAL g = LoadResource(nullptr, r))
      if (const char* p = (const char*)LockResource(g)) return std::string(p, SizeofResource(nullptr, r));
  char buf[MAX_PATH]; GetModuleFileNameA(nullptr, buf, MAX_PATH);
  std::string e(buf); size_t k = e.find_last_of("\\/"); e = k == std::string::npos ? "." : e.substr(0, k);
  for (const std::string& d : { e + "\\shaders", e + "\\..\\shaders", e + "\\..\\..\\shaders", std::string("shaders") }) {
    std::string s = readWholeFile(d + "\\" + name); if (!s.empty()) return s;
  }
  return "";
}

#define TP_GL_DEF(ret, name, args) PFN_tp_##name name = nullptr;
TP_GL_FUNCS(TP_GL_DEF)
#undef TP_GL_DEF

#define WGL_CONTEXT_MAJOR_VERSION_ARB 0x2091
#define WGL_CONTEXT_MINOR_VERSION_ARB 0x2092
#define WGL_CONTEXT_FLAGS_ARB 0x2094
#define WGL_CONTEXT_PROFILE_MASK_ARB 0x9126
#define WGL_CONTEXT_CORE_PROFILE_BIT_ARB 0x00000001
typedef HGLRC(WINAPI* PFNWGLCREATECONTEXTATTRIBSARBPROC)(HDC, HGLRC, const int*);
typedef BOOL(WINAPI* PFNWGLSWAPINTERVALEXTPROC)(int);

static void* getProc(const char* name) {
  void* p = (void*)wglGetProcAddress(name);
  if (p == nullptr || p == (void*)1 || p == (void*)2 || p == (void*)3 || p == (void*)-1) {
    static HMODULE gl = LoadLibraryA("opengl32.dll");
    p = (void*)GetProcAddress(gl, name);
  }
  return p;
}

bool loadGLFunctions(std::string* missing) {
  bool ok = true;
#define TP_GL_LOAD(ret, name, args) \
  name = (PFN_tp_##name)getProc(#name); \
  if (!name) { ok = false; if (missing) *missing += std::string(#name) + " "; }
  TP_GL_FUNCS(TP_GL_LOAD)
#undef TP_GL_LOAD
  return ok;
}

static void setPixelFormat(HDC dc) {
  PIXELFORMATDESCRIPTOR pfd = {};
  pfd.nSize = sizeof pfd; pfd.nVersion = 1;
  pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
  pfd.iPixelType = PFD_TYPE_RGBA; pfd.cColorBits = 32; pfd.cDepthBits = 0; pfd.iLayerType = PFD_MAIN_PLANE;
  int pf = ChoosePixelFormat(dc, &pfd);
  SetPixelFormat(dc, pf, &pfd);
}

HGLRC createGLContext(HDC dc, bool vsync) {
  setPixelFormat(dc);
  HGLRC tmp = wglCreateContext(dc);
  if (!tmp) return nullptr;
  wglMakeCurrent(dc, tmp);
  auto create = (PFNWGLCREATECONTEXTATTRIBSARBPROC)wglGetProcAddress("wglCreateContextAttribsARB");
  HGLRC rc = nullptr;
  if (create) {
    const int attr[] = { WGL_CONTEXT_MAJOR_VERSION_ARB, 4, WGL_CONTEXT_MINOR_VERSION_ARB, 3,
                         WGL_CONTEXT_PROFILE_MASK_ARB, WGL_CONTEXT_CORE_PROFILE_BIT_ARB, 0 };
    rc = create(dc, nullptr, attr);
  }
  wglMakeCurrent(nullptr, nullptr);
  wglDeleteContext(tmp);
  if (!rc) return nullptr;
  wglMakeCurrent(dc, rc);
  static std::once_flag once;
  static bool loaded = false;
  std::call_once(once, [] { loaded = loadGLFunctions(); });
  if (!loaded) { wglMakeCurrent(nullptr, nullptr); wglDeleteContext(rc); return nullptr; }
  auto swapInterval = (PFNWGLSWAPINTERVALEXTPROC)wglGetProcAddress("wglSwapIntervalEXT");
  if (swapInterval) swapInterval(vsync ? 1 : 0);
  return rc;
}

static thread_local HWND tHiddenWnd = nullptr;
static thread_local HDC tHiddenDC = nullptr;
static thread_local HGLRC tHiddenRC = nullptr;

bool createHiddenGLContext() {
  static ATOM cls = 0;
  if (!cls) {
    WNDCLASSA wc = {};
    wc.style = CS_OWNDC; wc.lpfnWndProc = DefWindowProcA; wc.hInstance = GetModuleHandleA(nullptr);
    wc.lpszClassName = "TPHiddenGL";
    cls = RegisterClassA(&wc);
  }
  tHiddenWnd = CreateWindowA("TPHiddenGL", "gl", WS_OVERLAPPEDWINDOW, 0, 0, 16, 16, nullptr, nullptr, GetModuleHandleA(nullptr), nullptr);
  if (!tHiddenWnd) return false;
  tHiddenDC = GetDC(tHiddenWnd);
  tHiddenRC = createGLContext(tHiddenDC, false);
  return tHiddenRC != nullptr;
}
void destroyHiddenGLContext() {
  if (tHiddenRC) { wglMakeCurrent(nullptr, nullptr); wglDeleteContext(tHiddenRC); tHiddenRC = nullptr; }
  if (tHiddenWnd) { ReleaseDC(tHiddenWnd, tHiddenDC); DestroyWindow(tHiddenWnd); tHiddenWnd = nullptr; }
}

const char* glRendererString() {
  static std::string s;
  s = std::string((const char*)glGetString(GL_RENDERER)) + " / OpenGL " + (const char*)glGetString(GL_VERSION);
  return s.c_str();
}

static GLuint compileShader(GLenum type, const std::string& src, std::string* log) {
  GLuint s = glCreateShader(type);
  const char* p = src.c_str();
  glShaderSource(s, 1, &p, nullptr);
  glCompileShader(s);
  GLint ok = 0; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    GLint n = 0; glGetShaderiv(s, GL_INFO_LOG_LENGTH, &n);
    std::string l(n > 1 ? n : 1, '\0'); glGetShaderInfoLog(s, n, nullptr, &l[0]);
    if (log) *log += l;
    glDeleteShader(s); return 0;
  }
  return s;
}
static GLuint link(GLuint a, GLuint b, std::string* log) {
  GLuint p = glCreateProgram();
  glAttachShader(p, a); if (b) glAttachShader(p, b);
  glLinkProgram(p);
  glDeleteShader(a); if (b) glDeleteShader(b);
  GLint ok = 0; glGetProgramiv(p, GL_LINK_STATUS, &ok);
  if (!ok) {
    GLint n = 0; glGetProgramiv(p, GL_INFO_LOG_LENGTH, &n);
    std::string l(n > 1 ? n : 1, '\0'); glGetProgramInfoLog(p, n, nullptr, &l[0]);
    if (log) *log += l;
    glDeleteProgram(p); return 0;
  }
  return p;
}
GLuint compileProgram(const std::string& vs, const std::string& fs, std::string* log) {
  GLuint a = compileShader(GL_VERTEX_SHADER, vs, log); if (!a) return 0;
  GLuint b = compileShader(GL_FRAGMENT_SHADER, fs, log); if (!b) { glDeleteShader(a); return 0; }
  return link(a, b, log);
}
GLuint compileCompute(const std::string& cs, std::string* log) {
  GLuint a = compileShader(GL_COMPUTE_SHADER, cs, log); if (!a) return 0;
  return link(a, 0, log);
}
