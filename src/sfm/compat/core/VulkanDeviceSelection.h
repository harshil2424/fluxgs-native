#pragma once
// Pure-CUDA, zero-Vulkan shim matching spirula::vkselect symbols used by sfm.
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static constexpr uint32_t VK_UUID_SIZE = 16;

namespace spirula {
namespace vkselect {

struct DeviceRecord {
    int index = -1;
    std::string name;
    std::string type;
    uint64_t vram_bytes = 0;
    uint64_t others_bytes = 0;
    bool usable = false;
    std::string unusable_reason;
    uint8_t uuid[VK_UUID_SIZE] = {};
    std::string driver;
};

inline bool uuidEquals(const uint8_t a[VK_UUID_SIZE], const uint8_t b[VK_UUID_SIZE]) {
    return std::memcmp(a, b, VK_UUID_SIZE) == 0;
}

inline std::string uuidSelector(const uint8_t uuid[VK_UUID_SIZE]) {
    static const char* hex = "0123456789abcdef";
    std::string s = "uuid:";
    for (uint32_t i = 0; i < VK_UUID_SIZE; ++i) {
        s += hex[uuid[i] >> 4];
        s += hex[uuid[i] & 0xf];
    }
    return s;
}

struct Request {
    enum class Kind { Auto, Ordinal, Uuid, Name, Invalid };
    Kind kind = Kind::Auto;
    std::string text;
    int ordinal = -1;
    bool explicit_request = false;
};

enum class ResolveStatus { Ok, NoDevice, NotFound, Ambiguous, Invalid };

struct Resolution {
    ResolveStatus status = ResolveStatus::NoDevice;
    int index = -1;
    std::string selector;
    std::string name;
    std::string error;
    bool ok() const { return status == ResolveStatus::Ok; }
};

inline Request parseRequest(const std::string& raw) {
    Request r;
    r.text = raw;
    if (raw.empty() || raw == "auto") {
        r.kind = Request::Kind::Auto;
        return r;
    }
    if (raw.rfind("uuid:", 0) == 0) {
        r.kind = Request::Kind::Uuid;
        return r;
    }
    bool allDigits = !raw.empty();
    for (unsigned char c : raw) {
        if (!std::isdigit(c)) {
            allDigits = false;
            break;
        }
    }
    if (allDigits) {
        r.kind = Request::Kind::Ordinal;
        r.ordinal = std::atoi(raw.c_str());
        return r;
    }
    r.kind = Request::Kind::Name;
    return r;
}

inline Request requestFrom(const std::string& raw, bool explicit_request) {
    Request r = parseRequest(raw);
    r.explicit_request = explicit_request;
    return r;
}

inline Resolution resolveRequest(const Request& req,
                                 const std::vector<DeviceRecord>& devices) {
    Resolution res;
    if (devices.empty()) {
        res.status = ResolveStatus::NoDevice;
        res.error = "No CUDA devices available";
        return res;
    }
    const DeviceRecord* picked = nullptr;
    if (req.kind == Request::Kind::Auto) {
        picked = &devices[0];
    } else if (req.kind == Request::Kind::Ordinal) {
        for (const auto& d : devices) {
            if (d.index == req.ordinal) {
                picked = &d;
                break;
            }
        }
    } else if (req.kind == Request::Kind::Uuid) {
        for (const auto& d : devices) {
            if (uuidSelector(d.uuid) == req.text) {
                picked = &d;
                break;
            }
        }
    } else if (req.kind == Request::Kind::Name) {
        for (const auto& d : devices) {
            if (d.name.find(req.text) != std::string::npos) {
                picked = &d;
                break;
            }
        }
    }
    if (!picked) {
        res.status = ResolveStatus::NotFound;
        res.error = "Requested CUDA device not found: " + req.text;
        return res;
    }
    res.status = ResolveStatus::Ok;
    res.index = picked->index;
    res.selector = uuidSelector(picked->uuid);
    res.name = picked->name;
    return res;
}

}  // namespace vkselect
}  // namespace spirula
