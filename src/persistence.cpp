#include "decodefabric/persistence.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#ifdef _WIN32
#include <io.h>
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace decodefabric {

namespace fs = std::filesystem;

// Turn an arbitrary scope key into a safe, deterministic filename component.
static std::string sanitize(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.')
      out.push_back(c);
    else
      out.push_back('_');
  }
  if (out != s) {
    // Another scope may have the same replaced name: "a/b" is not "a_b".
    std::uint64_t h = 1469598103934665603ull;
    for (char c : s) { h ^= static_cast<unsigned char>(c); h *= 1099511628211ull; }
    char tail[20];
    std::snprintf(tail, sizeof(tail), "-%016llx", static_cast<unsigned long long>(h));
    out += tail;
  }
  return out;
}

// Puts the finished file in place of the record in one step.
static bool replace_file(const fs::path& from, const fs::path& to) {
#ifdef _WIN32
  // A reader or a virus scanner may hold the record for a moment.
  for (int i = 0; i < 100; ++i) {
    if (MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return true;
    const DWORD e = GetLastError();
    if (e != ERROR_ACCESS_DENIED && e != ERROR_SHARING_VIOLATION && e != ERROR_LOCK_VIOLATION) return false;
    Sleep(20);
  }
  return false;
#else
  std::error_code ec;
  fs::rename(from, to, ec);
  return !ec;
#endif
}

static bool write_through(const std::string& path, const std::vector<std::uint8_t>& bytes) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  bool ok = bytes.empty() || std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
  ok = std::fflush(f) == 0 && ok;
#ifdef _WIN32
  ok = _commit(_fileno(f)) == 0 && ok;
#else
  ok = fsync(fileno(f)) == 0 && ok;
#endif
  return std::fclose(f) == 0 && ok;
}

static std::string record_path(const std::string& dir, const std::string& scope) {
  return (fs::path(dir) / (sanitize(scope) + ".rec")).string();
}

FilePersistence::FilePersistence(std::string directory) : directory_(std::move(directory)) {
  std::error_code ec;
  fs::create_directories(directory_, ec);
}

Result<void> FilePersistence::write(const std::string& scope,
                                    const std::vector<std::uint8_t>& bytes) {
  std::error_code ec;
  fs::create_directories(directory_, ec);
  std::string path = record_path(directory_, scope);
  // Each write has its own temporary file, and the previous record stays in
  // place until the new one is complete on the disk.
  static std::atomic<std::uint64_t> writes{0};
#ifdef _WIN32
  const int pid = _getpid();
#else
  const int pid = static_cast<int>(getpid());
#endif
  const std::string tmp = path + "." + std::to_string(pid) + "-" + std::to_string(++writes) + ".tmp";
  if (!write_through(tmp, bytes)) {
    fs::remove(tmp, ec);
    return failed<void>(ErrorCode::PersistenceIoError, "cannot write record");
  }
  if (!replace_file(tmp, path)) {
    fs::remove(tmp, ec);
    return failed<void>(ErrorCode::PersistenceIoError, "cannot commit record");
  }
  return Result<void>::success();
}

Result<std::vector<std::uint8_t>> FilePersistence::read(const std::string& scope) {
  std::string path = record_path(directory_, scope);
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) return failed<std::vector<std::uint8_t>>(ErrorCode::PersistenceIoError, "record not found");
  std::streamsize n = ifs.tellg();
  if (n < 0) return failed<std::vector<std::uint8_t>>(ErrorCode::PersistenceIoError, "cannot read record");
  ifs.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(n));
  if (n > 0) ifs.read(reinterpret_cast<char*>(bytes.data()), n);
  if (!ifs || (n > 0 && ifs.gcount() != n))
    return failed<std::vector<std::uint8_t>>(ErrorCode::PersistenceIoError, "cannot read record");
  return Result<std::vector<std::uint8_t>>::ok(std::move(bytes));
}

Result<bool> FilePersistence::exists(const std::string& scope) {
  std::error_code ec;
  bool r = fs::exists(record_path(directory_, scope), ec);
  if (ec) return failed<bool>(ErrorCode::PersistenceIoError, "cannot look for record");
  return Result<bool>::ok(r);
}

Result<void> FilePersistence::remove(const std::string& scope) {
  std::error_code ec;
  fs::remove(record_path(directory_, scope), ec);
  if (ec) return failed<void>(ErrorCode::PersistenceIoError, "cannot remove record");
  return Result<void>::success();
}

Result<std::vector<std::string>> FilePersistence::list() {
  std::vector<std::string> out;
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator(directory_, ec)) {
    if (entry.is_regular_file() && entry.path().extension() == ".rec") {
      out.push_back(entry.path().stem().string());
    }
  }
  if (ec) return failed<std::vector<std::string>>(ErrorCode::PersistenceIoError, "cannot list records");
  return Result<std::vector<std::string>>::ok(std::move(out));
}

}  // namespace decodefabric
