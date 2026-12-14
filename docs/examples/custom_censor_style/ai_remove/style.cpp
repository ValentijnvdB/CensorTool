// Example custom censor style for the cpp backend: ai_remove, which inpaints the area with a ComfyUI workflow
// (e.g. to add clothing). The same style as style.py next to it, which the python backend runs. No options: the
// ComfyUI host, port and workflow are in settings.yml in this folder (see README.md).
//
// A plugin only gets raw pixel buffers, so this file has its own small HTTP client (plain http, POSIX sockets),
// JSON reader/writer and PNG encoder/decoder. zlib does the compression (build.yml links it).
// CensorTool compiles this file when a profile with backend: cpp uses the style; it defines CS_STYLE_DIR as this
// folder.

#include "censor_style_plugin.h"

#include <zlib.h>

#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef CS_STYLE_DIR
#define CS_STYLE_DIR "."
#endif

namespace {

using Bytes = std::string;  // binary data

const std::string FOLDER = CS_STYLE_DIR;
const std::string SETTINGS_FILE = FOLDER + "/settings.yml";
constexpr int CONNECT_TIMEOUT_SECONDS = 10, READ_TIMEOUT_SECONDS = 60;

std::string readFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("can't read " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string trim(const std::string& s) {
    const auto begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return "";
    return s.substr(begin, s.find_last_not_of(" \t\r\n") - begin + 1);
}

// ------------------------------------------------ settings.yml ------------------------------------------------

struct Settings {
    std::string host = "localhost";
    int port = 8188;
    std::string workflow = FOLDER + "/workflow.json";
    double timeoutSeconds = 300;
};

// settings.yml holds plain "key: value" lines (a value may be quoted; # starts a comment).
Settings readSettings() {
    Settings settings;
    std::istringstream in(readFile(SETTINGS_FILE));
    std::string line;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        const auto colon = line.find(':');
        if (colon == std::string::npos) throw std::runtime_error(SETTINGS_FILE + ": expected 'key: value': " + line);
        const std::string key = trim(line.substr(0, colon));
        std::string value = trim(line.substr(colon + 1));
        if (!value.empty() && (value[0] == '"' || value[0] == '\'')) {
            const auto end = value.find(value[0], 1);
            if (end == std::string::npos) throw std::runtime_error(SETTINGS_FILE + ": unclosed quote: " + line);
            value = value.substr(1, end - 1);
        } else {
            const auto hash = value.find(" #");
            if (hash != std::string::npos) value = trim(value.substr(0, hash));
        }
        auto number = [&](double low, double high) {
            char* end = nullptr;
            const double d = std::strtod(value.c_str(), &end);
            if (value.empty() || *end != '\0' || !(d > low && d < high))
                throw std::runtime_error(SETTINGS_FILE + ": " + key + " is not a valid number: " + value);
            return d;
        };
        if (key == "comfy_host") settings.host = value;
        else if (key == "comfy_port") {
            const double port = number(0, 65536);
            if (port != std::floor(port)) throw std::runtime_error(SETTINGS_FILE + ": comfy_port must be an integer");
            settings.port = static_cast<int>(port);
        }
        else if (key == "comfy_workflow") settings.workflow = !value.empty() && value[0] == '/' ? value : FOLDER + "/" + value;
        else if (key == "timeout_seconds") settings.timeoutSeconds = number(0, 1e9);
        else throw std::runtime_error(SETTINGS_FILE + ": unknown key '" + key + "'");
    }
    if (settings.host.rfind("https://", 0) == 0)
        throw std::runtime_error(SETTINGS_FILE + ": style.cpp can't connect over https, only http");
    if (settings.host.rfind("http://", 0) == 0) settings.host = settings.host.substr(7);
    while (!settings.host.empty() && settings.host.back() == '/') settings.host.pop_back();
    return settings;
}

// ------------------------------------------------ JSON ------------------------------------------------

struct Json {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    std::string text;                                  // String: the value; Bool/Number: as written
    std::vector<Json> items;                           // Array
    std::vector<std::pair<std::string, Json>> fields;  // Object, in order

    const Json* get(const std::string& key) const {
        if (type != Object) return nullptr;
        for (const auto& [k, v] : fields)
            if (k == key) return &v;
        return nullptr;
    }
    Json* get(const std::string& key) { return const_cast<Json*>(static_cast<const Json*>(this)->get(key)); }
    std::string str(const std::string& key, const std::string& fallback = "") const {
        const Json* v = get(key);
        return v && v->type == String ? v->text : fallback;
    }
    static Json string(std::string s) {
        Json j;
        j.type = String;
        j.text = std::move(s);
        return j;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    Json parseDocument() {
        Json value = parseValue();
        skipSpace();
        if (pos_ != s_.size()) fail("unexpected text after the value");
        return value;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    [[noreturn]] void fail(const std::string& what) const {
        throw std::runtime_error("invalid JSON at offset " + std::to_string(pos_) + ": " + what);
    }
    void skipSpace() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r'))
            ++pos_;
    }
    bool consume(const char* word) {
        const size_t n = strlen(word);
        if (s_.compare(pos_, n, word) != 0) return false;
        pos_ += n;
        return true;
    }
    Json parseValue() {
        skipSpace();
        if (pos_ >= s_.size()) fail("unexpected end");
        Json j;
        const char c = s_[pos_];
        if (c == '{') {
            j.type = Json::Object;
            ++pos_;
            skipSpace();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return j; }
            while (true) {
                skipSpace();
                if (pos_ >= s_.size() || s_[pos_] != '"') fail("expected a key");
                std::string key = parseString();
                skipSpace();
                if (pos_ >= s_.size() || s_[pos_] != ':') fail("expected ':'");
                ++pos_;
                j.fields.emplace_back(std::move(key), parseValue());
                skipSpace();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return j; }
                fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            j.type = Json::Array;
            ++pos_;
            skipSpace();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return j; }
            while (true) {
                j.items.push_back(parseValue());
                skipSpace();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return j; }
                fail("expected ',' or ']'");
            }
        }
        if (c == '"') return Json::string(parseString());
        if (consume("true")) { j.type = Json::Bool; j.text = "true"; return j; }
        if (consume("false")) { j.type = Json::Bool; j.text = "false"; return j; }
        if (consume("null")) return j;
        const size_t start = pos_;
        while (pos_ < s_.size() && strchr("+-0123456789.eE", s_[pos_]) != nullptr) ++pos_;
        if (pos_ == start) fail("unexpected character");
        j.type = Json::Number;
        j.text = s_.substr(start, pos_ - start);
        return j;
    }
    unsigned hex4() {
        if (pos_ + 4 > s_.size()) fail("short \\u escape");
        unsigned v = 0;
        for (int i = 0; i < 4; ++i) {
            const char h = s_[pos_++];
            v <<= 4;
            if (h >= '0' && h <= '9') v |= h - '0';
            else if (h >= 'a' && h <= 'f') v |= h - 'a' + 10;
            else if (h >= 'A' && h <= 'F') v |= h - 'A' + 10;
            else fail("bad \\u escape");
        }
        return v;
    }
    std::string parseString() {
        ++pos_;  // opening quote
        std::string out;
        while (true) {
            if (pos_ >= s_.size()) fail("unclosed string");
            const char c = s_[pos_++];
            if (c == '"') return out;
            if (c != '\\') { out += c; continue; }
            if (pos_ >= s_.size()) fail("unclosed string");
            const char e = s_[pos_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    unsigned cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && consume("\\u")) {
                        const unsigned low = hex4();
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    }
                    if (cp < 0x80) out += static_cast<char>(cp);
                    else if (cp < 0x800) {
                        out += static_cast<char>(0xC0 | (cp >> 6));
                        out += static_cast<char>(0x80 | (cp & 0x3F));
                    } else if (cp < 0x10000) {
                        out += static_cast<char>(0xE0 | (cp >> 12));
                        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                        out += static_cast<char>(0x80 | (cp & 0x3F));
                    } else {
                        out += static_cast<char>(0xF0 | (cp >> 18));
                        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
                        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                        out += static_cast<char>(0x80 | (cp & 0x3F));
                    }
                    break;
                }
                default: fail("bad escape");
            }
        }
    }
};

Json parseJson(const std::string& s) { return JsonParser(s).parseDocument(); }

void writeJsonString(std::string& out, const std::string& s) {
    out += '"';
    for (const char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    out += '"';
}

void writeJson(std::string& out, const Json& j) {
    switch (j.type) {
        case Json::Null: out += "null"; break;
        case Json::Bool:
        case Json::Number: out += j.text; break;
        case Json::String: writeJsonString(out, j.text); break;
        case Json::Array:
            out += '[';
            for (size_t i = 0; i < j.items.size(); ++i) {
                if (i) out += ',';
                writeJson(out, j.items[i]);
            }
            out += ']';
            break;
        case Json::Object:
            out += '{';
            for (size_t i = 0; i < j.fields.size(); ++i) {
                if (i) out += ',';
                writeJsonString(out, j.fields[i].first);
                out += ':';
                writeJson(out, j.fields[i].second);
            }
            out += '}';
            break;
    }
}

// The node whose _meta.title is title (an image loader in which the image or mask is put).
Json& findNode(Json& workflow, const std::string& title, const std::string& path) {
    for (auto& [id, node] : workflow.fields) {
        const Json* meta = node.get("_meta");
        if (meta && meta->str("title") == title) {
            Json* inputs = node.get("inputs");
            if (!inputs || inputs->type != Json::Object)
                throw std::runtime_error("the node titled '" + title + "' in " + path + " has no inputs");
            return node;
        }
    }
    throw std::runtime_error("the workflow " + path + " has no node titled '" + title + "' (an image loader)");
}

Json loadWorkflow(const std::string& path) {
    Json workflow;
    try {
        workflow = parseJson(readFile(path));
    } catch (const std::exception& e) {
        throw std::runtime_error("can't read the workflow " + path + ": " + e.what());
    }
    if (workflow.type != Json::Object)
        throw std::runtime_error("the workflow " + path + " must be a JSON object (ComfyUI's API format)");
    findNode(workflow, "IMAGE", path);
    findNode(workflow, "MASK", path);
    return workflow;
}

void setInput(Json& node, const std::string& key, const std::string& value) {
    Json* inputs = node.get("inputs");
    if (Json* existing = inputs->get(key)) *existing = Json::string(value);
    else inputs->fields.emplace_back(key, Json::string(value));
}

// ------------------------------------------------ HTTP ------------------------------------------------

struct Response {
    int status = 0;
    Bytes body;
};

class Socket {
public:
    explicit Socket(int fd) : fd_(fd) {}
    ~Socket() { if (fd_ >= 0) close(fd_); }
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    int fd() const { return fd_; }
private:
    int fd_;
};

void setTimeout(int fd, int option, int seconds) {
    timeval tv{};
    tv.tv_sec = seconds;
    setsockopt(fd, SOL_SOCKET, option, &tv, sizeof tv);
}

std::unique_ptr<Socket> connectTo(const std::string& host, int port) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* found = nullptr;
    const std::string service = std::to_string(port);
    if (const int rc = getaddrinfo(host.c_str(), service.c_str(), &hints, &found); rc != 0)
        throw std::runtime_error("can't resolve ComfyUI host '" + host + "': " + gai_strerror(rc));
    std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> list(found, freeaddrinfo);
    for (addrinfo* a = found; a; a = a->ai_next) {
        auto sock = std::make_unique<Socket>(socket(a->ai_family, a->ai_socktype, a->ai_protocol));
        if (sock->fd() < 0) continue;
        setTimeout(sock->fd(), SO_SNDTIMEO, CONNECT_TIMEOUT_SECONDS);  // also limits connect() on Linux
        setTimeout(sock->fd(), SO_RCVTIMEO, READ_TIMEOUT_SECONDS);
#ifdef SO_NOSIGPIPE
        const int one = 1;
        setsockopt(sock->fd(), SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
        if (connect(sock->fd(), a->ai_addr, a->ai_addrlen) == 0) return sock;
    }
    throw std::runtime_error("ComfyUI at " + host + ":" + service + " does not answer");
}

void sendAll(int fd, const std::string& data) {
#ifdef MSG_NOSIGNAL
    const int flags = MSG_NOSIGNAL;
#else
    const int flags = 0;
#endif
    size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = send(fd, data.data() + sent, data.size() - sent, flags);
        if (n <= 0) throw std::runtime_error("sending to ComfyUI failed");
        sent += static_cast<size_t>(n);
    }
}

Bytes decodeChunked(const Bytes& body) {
    Bytes out;
    size_t pos = 0;
    while (true) {
        const size_t eol = body.find("\r\n", pos);
        if (eol == std::string::npos) throw std::runtime_error("bad chunked response from ComfyUI");
        const size_t size = std::strtoul(body.substr(pos, eol - pos).c_str(), nullptr, 16);
        pos = eol + 2;
        if (size == 0) return out;
        if (pos + size > body.size()) throw std::runtime_error("truncated response from ComfyUI");
        out.append(body, pos, size);
        pos += size + 2;
    }
}

// One request on a new connection (Connection: close), the whole response read.
Response request(const Settings& s, const std::string& method, const std::string& path,
                 const std::string& contentType = "", const Bytes& body = "") {
    auto sock = connectTo(s.host, s.port);
    std::string head = method + " " + path + " HTTP/1.1\r\nHost: " + s.host + ":" + std::to_string(s.port) +
                       "\r\nConnection: close\r\nAccept-Encoding: identity\r\n";
    if (method == "POST")
        head += "Content-Type: " + contentType + "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    sendAll(sock->fd(), head + "\r\n" + body);

    Bytes raw;
    char buf[65536];
    while (true) {
        const ssize_t n = recv(sock->fd(), buf, sizeof buf, 0);
        if (n < 0) throw std::runtime_error("no answer from ComfyUI within " + std::to_string(READ_TIMEOUT_SECONDS) + " s");
        if (n == 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
    const size_t headerEnd = raw.find("\r\n\r\n");
    if (headerEnd == std::string::npos || raw.compare(0, 5, "HTTP/") != 0)
        throw std::runtime_error("ComfyUI sent an invalid HTTP response");
    Response res;
    res.status = std::atoi(raw.c_str() + raw.find(' ') + 1);
    std::string headers = raw.substr(0, headerEnd);
    std::transform(headers.begin(), headers.end(), headers.begin(), [](unsigned char c) { return std::tolower(c); });
    res.body = raw.substr(headerEnd + 4);
    if (headers.find("transfer-encoding: chunked") != std::string::npos) res.body = decodeChunked(res.body);
    return res;
}

std::string urlEncode(const std::string& s) {
    std::string out;
    for (const unsigned char c : s) {
        if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out += static_cast<char>(c);
        } else {
            char buf[4];
            snprintf(buf, sizeof buf, "%%%02X", c);
            out += buf;
        }
    }
    return out;
}

// ------------------------------------------------ PNG ------------------------------------------------

struct Pixels {
    int width = 0, height = 0, channels = 0;  // channels: 1 (gray) or 3 (BGR)
    std::vector<unsigned char> data;          // rows without padding
};

uint32_t readU32(const unsigned char* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}

void appendU32(Bytes& out, uint32_t v) {
    for (int shift = 24; shift >= 0; shift -= 8) out += static_cast<char>((v >> shift) & 0xFF);
}

void appendChunk(Bytes& out, const char* type, const Bytes& data) {
    appendU32(out, static_cast<uint32_t>(data.size()));
    const Bytes typed = std::string(type, 4) + data;
    out += typed;
    appendU32(out, static_cast<uint32_t>(crc32(0, reinterpret_cast<const Bytef*>(typed.data()),
                                               static_cast<uInt>(typed.size()))));
}

// 8-bit gray or RGB PNG (BGR input is swapped to RGB), every row with filter 0.
Bytes encodePng(const Pixels& img) {
    const size_t rowBytes = static_cast<size_t>(img.width) * img.channels;
    std::vector<unsigned char> raw;
    raw.reserve((rowBytes + 1) * img.height);
    for (int y = 0; y < img.height; ++y) {
        raw.push_back(0);
        const unsigned char* row = &img.data[y * rowBytes];
        for (int x = 0; x < img.width; ++x) {
            if (img.channels == 3) {
                raw.push_back(row[x * 3 + 2]);
                raw.push_back(row[x * 3 + 1]);
                raw.push_back(row[x * 3]);
            } else {
                raw.push_back(row[x]);
            }
        }
    }
    uLongf size = compressBound(static_cast<uLong>(raw.size()));
    Bytes compressed(size, '\0');
    if (compress2(reinterpret_cast<Bytef*>(&compressed[0]), &size, raw.data(), static_cast<uLong>(raw.size()), 6) != Z_OK)
        throw std::runtime_error("PNG compression failed");
    compressed.resize(size);

    Bytes ihdr;
    appendU32(ihdr, static_cast<uint32_t>(img.width));
    appendU32(ihdr, static_cast<uint32_t>(img.height));
    ihdr += static_cast<char>(8);                             // bit depth
    ihdr += static_cast<char>(img.channels == 3 ? 2 : 0);    // color type: RGB or gray
    ihdr += std::string(3, '\0');                              // compression, filter, no interlace
    Bytes png = "\x89PNG\r\n\x1a\n";
    appendChunk(png, "IHDR", ihdr);
    appendChunk(png, "IDAT", compressed);
    appendChunk(png, "IEND", "");
    return png;
}

int paeth(int a, int b, int c) {
    const int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

// Decodes a non-interlaced PNG (gray, RGB, palette, with or without alpha; 8 or 16 bit) into BGR.
Pixels decodePng(const Bytes& png) {
    const auto* p = reinterpret_cast<const unsigned char*>(png.data());
    if (png.size() < 8 || png.compare(0, 8, "\x89PNG\r\n\x1a\n") != 0)
        throw std::runtime_error("ComfyUI's output is not a PNG image");
    int width = 0, height = 0, depth = 0, colorType = 0;
    Bytes idat, palette;
    for (size_t pos = 8; pos + 12 <= png.size();) {
        const uint32_t length = readU32(p + pos);
        if (pos + 12 + length > png.size()) throw std::runtime_error("truncated PNG from ComfyUI");
        const std::string type = png.substr(pos + 4, 4);
        const unsigned char* data = p + pos + 8;
        if (type == "IHDR") {
            width = static_cast<int>(readU32(data));
            height = static_cast<int>(readU32(data + 4));
            depth = data[8];
            colorType = data[9];
            if (data[12] != 0) throw std::runtime_error("interlaced PNGs are not supported");
        } else if (type == "PLTE") {
            palette.assign(reinterpret_cast<const char*>(data), length);
        } else if (type == "IDAT") {
            idat.append(reinterpret_cast<const char*>(data), length);
        } else if (type == "IEND") {
            break;
        }
        pos += 12 + length;
    }
    int samples;
    switch (colorType) {
        case 0: samples = 1; break;
        case 2: samples = 3; break;
        case 3: samples = 1; break;
        case 4: samples = 2; break;
        case 6: samples = 4; break;
        default: throw std::runtime_error("unsupported PNG color type " + std::to_string(colorType));
    }
    if (width <= 0 || height <= 0 || !(depth == 8 || (depth == 16 && colorType != 3)))
        throw std::runtime_error("unsupported PNG (" + std::to_string(depth) + "-bit, color type " +
                                 std::to_string(colorType) + ")");
    const size_t bpp = static_cast<size_t>(samples) * depth / 8, stride = bpp * width;

    std::vector<unsigned char> raw((stride + 1) * height);
    uLongf rawSize = static_cast<uLongf>(raw.size());
    if (uncompress(raw.data(), &rawSize, reinterpret_cast<const Bytef*>(idat.data()),
                   static_cast<uLong>(idat.size())) != Z_OK || rawSize != raw.size())
        throw std::runtime_error("ComfyUI's PNG output could not be decompressed");

    std::vector<unsigned char> rows(stride * height), zero(stride, 0);
    for (int y = 0; y < height; ++y) {
        const unsigned char filter = raw[y * (stride + 1)];
        const unsigned char* in = &raw[y * (stride + 1) + 1];
        unsigned char* out = &rows[y * stride];
        const unsigned char* prev = y ? &rows[(y - 1) * stride] : zero.data();
        for (size_t i = 0; i < stride; ++i) {
            const int a = i >= bpp ? out[i - bpp] : 0, b = prev[i], c = i >= bpp ? prev[i - bpp] : 0;
            int v = in[i];
            switch (filter) {
                case 0: break;
                case 1: v += a; break;
                case 2: v += b; break;
                case 3: v += (a + b) / 2; break;
                case 4: v += paeth(a, b, c); break;
                default: throw std::runtime_error("bad PNG filter");
            }
            out[i] = static_cast<unsigned char>(v);
        }
    }

    Pixels img;
    img.width = width;
    img.height = height;
    img.channels = 3;
    img.data.resize(static_cast<size_t>(width) * height * 3);
    const size_t step = depth / 8;  // the high byte of a 16-bit sample
    for (size_t i = 0, n = static_cast<size_t>(width) * height; i < n; ++i) {
        const unsigned char* px = &rows[i * bpp];
        unsigned char r, g, b;
        if (colorType == 3) {
            const size_t index = px[0] * 3u;
            if (index + 3 > palette.size())
                throw std::runtime_error("PNG palette index out of range");
            r = palette[index]; g = palette[index + 1]; b = palette[index + 2];
        } else if (samples <= 2) {
            r = g = b = px[0];
        } else {
            r = px[0]; g = px[step]; b = px[2 * step];
        }
        img.data[i * 3] = b;
        img.data[i * 3 + 1] = g;
        img.data[i * 3 + 2] = r;
    }
    return img;
}

// ------------------------------------------------ ComfyUI ------------------------------------------------

std::string randomName() {
    thread_local std::mt19937_64 rng(std::random_device{}());
    char buf[40];
    snprintf(buf, sizeof buf, "%016llx%016llx", static_cast<unsigned long long>(rng()),
             static_cast<unsigned long long>(rng()));
    return buf;
}

Json parseReply(const Response& res, const std::string& what) {
    if (res.status != 200)
        throw std::runtime_error(what + " failed (HTTP " + std::to_string(res.status) + "): " + res.body.substr(0, 500));
    try {
        return parseJson(res.body);
    } catch (const std::exception& e) {
        throw std::runtime_error(what + ": ComfyUI sent " + e.what());
    }
}

std::string upload(const Settings& s, const Pixels& img, const std::string& filename) {
    const std::string boundary = "----censortool" + randomName();
    Bytes body;
    body += "--" + boundary + "\r\nContent-Disposition: form-data; name=\"image\"; filename=\"" + filename +
            "\"\r\nContent-Type: image/png\r\n\r\n" + encodePng(img) + "\r\n";
    body += "--" + boundary + "\r\nContent-Disposition: form-data; name=\"type\"\r\n\r\ninput\r\n";
    body += "--" + boundary + "\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n";
    body += "--" + boundary + "--\r\n";
    const Json reply = parseReply(request(s, "POST", "/upload/image", "multipart/form-data; boundary=" + boundary, body),
                                  "uploading '" + filename + "' to ComfyUI");
    const std::string name = reply.str("name");
    if (name.empty()) throw std::runtime_error("ComfyUI's upload reply has no name");
    return name;
}

// ComfyUI's output for the whole image and mask, as BGR.
Pixels inpaint(const Pixels& image, const Pixels& mask) {
    const Settings s = readSettings();
    Json workflow = loadWorkflow(s.workflow);
    const std::string name = randomName();
    setInput(findNode(workflow, "IMAGE", s.workflow), "image", upload(s, image, name + ".png"));
    setInput(findNode(workflow, "MASK", s.workflow), "image", upload(s, mask, name + "_mask.png"));

    std::string payload = "{\"prompt\":";
    writeJson(payload, workflow);
    payload += ",\"client_id\":\"censortool\"}";
    const std::string promptId = parseReply(request(s, "POST", "/prompt", "application/json", payload),
                                            "queueing the ComfyUI workflow").str("prompt_id");
    if (promptId.empty()) throw std::runtime_error("ComfyUI's reply has no prompt_id");

    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(static_cast<long long>(s.timeoutSeconds * 1000));
    Json history;
    const Json* entry = nullptr;
    while (true) {
        history = parseReply(request(s, "GET", "/history/" + urlEncode(promptId)), "polling ComfyUI's history");
        if ((entry = history.get(promptId))) break;
        if (std::chrono::steady_clock::now() > deadline)
            throw std::runtime_error("ComfyUI did not finish within " + std::to_string(s.timeoutSeconds) +
                                     " s (timeout_seconds in " + SETTINGS_FILE + ")");
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }

    const Json* status = entry->get("status");
    if (status && status->str("status_str") == "error")
        throw std::runtime_error("the ComfyUI workflow failed (see ComfyUI's log)");
    const Json* outputs = entry->get("outputs");
    if (outputs && outputs->type == Json::Object) {
        for (const auto& [node, output] : outputs->fields) {
            const Json* images = output.get("images");
            if (!images || images->type != Json::Array) continue;
            for (const Json& info : images->items) {
                std::string query = "/view?filename=" + urlEncode(info.str("filename")) +
                                    "&type=" + urlEncode(info.str("type", "output"));
                if (!info.str("subfolder").empty()) query += "&subfolder=" + urlEncode(info.str("subfolder"));
                const Response res = request(s, "GET", query);
                if (res.status != 200)
                    throw std::runtime_error("fetching the output image from ComfyUI failed (HTTP " +
                                             std::to_string(res.status) + ")");
                return decodePng(res.body);
            }
        }
    }
    throw std::runtime_error("the ComfyUI workflow has no image output");
}

// The pixel of img at (x, y) of a width x height image, sampled bilinearly when img has another size.
void sample(const Pixels& img, int width, int height, int x, int y, unsigned char* out) {
    if (img.width == width && img.height == height) {
        std::copy_n(&img.data[(static_cast<size_t>(y) * width + x) * 3], 3, out);
        return;
    }
    const double fx = std::clamp((x + 0.5) * img.width / width - 0.5, 0.0, img.width - 1.0);
    const double fy = std::clamp((y + 0.5) * img.height / height - 0.5, 0.0, img.height - 1.0);
    const int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy);
    const int x1 = std::min(x0 + 1, img.width - 1), y1 = std::min(y0 + 1, img.height - 1);
    const double dx = fx - x0, dy = fy - y0;
    for (int c = 0; c < 3; ++c) {
        auto at = [&](int px, int py) { return img.data[(static_cast<size_t>(py) * img.width + px) * 3 + c]; };
        const double v = (at(x0, y0) * (1 - dx) + at(x1, y0) * dx) * (1 - dy) + (at(x0, y1) * (1 - dx) + at(x1, y1) * dx) * dy;
        out[c] = static_cast<unsigned char>(std::lround(v));
    }
}

} // namespace

extern "C" int cs_priority(void) { return 0; }  // first, before blur (5): the others censor on top of it

extern "C" int cs_validate(const cs_options* options, char* error, int error_size) {
    if (options->count > 0)
        return cs_set_error(error, error_size, "ai_remove has no options (got %s); its ComfyUI settings are in %s",
                            options->keys[0], SETTINGS_FILE.c_str());
    try {
        loadWorkflow(readSettings().workflow);
    } catch (const std::exception& e) {
        return cs_set_error(error, error_size, "%s", e.what());
    }
    return 0;
}

// Sends the whole image and the area's mask to ComfyUI; only the area is taken from its output.
extern "C" int cs_censor(cs_image* region, const cs_mask* mask, const cs_options*, const cs_context* context,
                         char* error, int error_size) {
    try {
        const cs_image& src = *context->image;
        Pixels image, fullMask;
        image.width = fullMask.width = src.width;
        image.height = fullMask.height = src.height;
        image.channels = 3;
        fullMask.channels = 1;
        image.data.resize(static_cast<size_t>(src.width) * src.height * 3);
        for (int y = 0; y < src.height; ++y)
            std::copy_n(src.data + static_cast<size_t>(y) * src.stride, static_cast<size_t>(src.width) * 3,
                        &image.data[static_cast<size_t>(y) * src.width * 3]);
        fullMask.data.assign(static_cast<size_t>(src.width) * src.height, 0);
        for (int y = 0; y < mask->height; ++y)
            std::copy_n(mask->data + static_cast<size_t>(y) * mask->stride, mask->width,
                        &fullMask.data[static_cast<size_t>(context->y + y) * src.width + context->x]);

        const Pixels result = inpaint(image, fullMask);
        for (int y = 0; y < region->height; ++y)
            for (int x = 0; x < region->width; ++x)
                sample(result, src.width, src.height, context->x + x, context->y + y,
                       region->data + static_cast<size_t>(y) * region->stride + static_cast<size_t>(x) * 3);
        return 0;
    } catch (const std::exception& e) {
        return cs_set_error(error, error_size, "%s", e.what());
    }
}
