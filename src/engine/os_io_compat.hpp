#pragma once
// os_io_compat.hpp — Portable 64-bit OS File I/O, Read-Only Memory Mapping & Aligned Alloc
// Abstracts POSIX (Linux/macOS) and Win32 (MinGW/MSVC) behind a single clean interface.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <malloc.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace orochi::os_io {

static inline int open_ro(const char* path) {
#ifdef _WIN32
    return ::_open(path, _O_RDONLY | _O_BINARY);
#else
    return ::open(path, O_RDONLY);
#endif
}

static inline void close_fd(int fd) {
    if (fd < 0) return;
#ifdef _WIN32
    ::_close(fd);
#else
    ::close(fd);
#endif
}

static inline int dup_fd(int fd) {
#ifdef _WIN32
    return ::_dup(fd);
#else
    return ::dup(fd);
#endif
}

static inline FILE* fdopen_rb(int fd) {
#ifdef _WIN32
    return ::_fdopen(fd, "rb");
#else
    return ::fdopen(fd, "rb");
#endif
}

static inline bool fstat_size(int fd, uint64_t& out_size) {
#ifdef _WIN32
    struct __stat64 st{};
    if (::_fstat64(fd, &st) != 0) return false;
    out_size = (st.st_size > 0) ? (uint64_t)st.st_size : 0ULL;
    return true;
#else
    struct stat st{};
    if (::fstat(fd, &st) != 0) return false;
    out_size = (st.st_size > 0) ? (uint64_t)st.st_size : 0ULL;
    return true;
#endif
}

static inline int fseek64(FILE* fp, int64_t off, int whence) {
#ifdef _WIN32
    return ::_fseeki64(fp, off, whence);
#else
    return ::fseeko(fp, (off_t)off, whence);
#endif
}

static inline int64_t ftell64(FILE* fp) {
#ifdef _WIN32
    return ::_ftelli64(fp);
#else
    return (int64_t)::ftello(fp);
#endif
}

// Thread-safe positional read (never modifies file pointer; streams in <=64 MiB chunks)
static inline bool pread_exact(int fd, void* dst, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
#ifdef _WIN32
    HANDLE h = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE) return false;
    constexpr size_t CHUNK = 64ULL * 1024ULL * 1024ULL;
    while (got < n) {
        DWORD want = static_cast<DWORD>(std::min(CHUNK, n - got));
        uint64_t pos = off + got;
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(pos & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        DWORD rd = 0;
        if (!::ReadFile(h, p + got, want, &rd, &ov) || rd == 0) return false;
        got += static_cast<size_t>(rd);
    }
    return true;
#else
    while (got < n) {
        ssize_t r = ::pread(fd, p + got, n - got, (off_t)(off + got));
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
#endif
}

// Read-only memory mapping (returns nullptr on failure; never MAP_FAILED)
static inline const uint8_t* mmap_ro(int fd, size_t sz) {
    if (fd < 0 || sz == 0) return nullptr;
#ifdef _WIN32
    HANDLE h = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE) return nullptr;
    HANDLE hm = ::CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) return nullptr;
    void* view = ::MapViewOfFile(hm, FILE_MAP_READ, 0, 0, sz);
    ::CloseHandle(hm); // Windows keeps the mapping alive while the view is mapped
    return static_cast<const uint8_t*>(view);
#else
    void* mp = ::mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
    return (mp == MAP_FAILED) ? nullptr : static_cast<const uint8_t*>(mp);
#endif
}

static inline void munmap_ro(const void* ptr, size_t sz) {
    if (!ptr) return;
#ifdef _WIN32
    (void)sz;
    ::UnmapViewOfFile(ptr);
#else
    ::munmap(const_cast<void*>(ptr), sz);
#endif
}

static inline void madvise_random(const void* ptr, size_t sz) {
#if !defined(_WIN32)
    if (ptr && sz > 0) ::posix_madvise(const_cast<void*>(ptr), sz, POSIX_MADV_RANDOM);
#else
    (void)ptr; (void)sz;
#endif
}

static inline void madvise_willneed(const void* ptr, size_t sz) {
#if !defined(_WIN32)
    if (ptr && sz > 0) ::posix_madvise(const_cast<void*>(ptr), sz, POSIX_MADV_WILLNEED);
#else
    (void)ptr; (void)sz;
#endif
}

static inline void madvise_dontneed(const void* ptr, size_t sz) {
#if !defined(_WIN32)
    if (ptr && sz > 0) ::madvise(const_cast<void*>(ptr), sz, MADV_DONTNEED);
#else
    (void)ptr; (void)sz;
#endif
}

static inline void* aligned_alloc_bytes(size_t align, size_t sz) {
#ifdef _WIN32
    return ::_aligned_malloc(sz, align);
#else
    void* p = nullptr;
    return (::posix_memalign(&p, align, sz) == 0) ? p : nullptr;
#endif
}

static inline void aligned_free_bytes(void* p) {
    if (!p) return;
#ifdef _WIN32
    ::_aligned_free(p);
#else
    std::free(p);
#endif
}

static inline std::string exe_dir() {
    char buf[1024]{};
#ifdef _WIN32
    DWORD n = ::GetModuleFileNameA(nullptr, buf, (DWORD)(sizeof(buf) - 1));
    if (n == 0 || n >= sizeof(buf) - 1) return "";
    buf[n] = '\0';
#elif defined(__linux__)
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return "";
    buf[n] = '\0';
#else
    return "";
#endif
    std::string ep(buf);
    size_t sl = ep.find_last_of("/\\");
    return (sl != std::string::npos) ? ep.substr(0, sl) : "";
}

} // namespace orochi::os_io
