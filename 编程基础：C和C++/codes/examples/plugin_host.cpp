#include <dlfcn.h>

#include <iostream>
#include <memory>
#include <stdexcept>

#include "check.hpp"
#include "interview/c_api.h"

struct LibraryCloser {
    void operator()(void* handle) const noexcept {
        if (handle != nullptr) {
            dlclose(handle);
        }
    }
};

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            throw std::runtime_error("usage: plugin_host /absolute/path/to/library");
        }
        // Declared first, so it is destroyed after the session on every path.
        std::unique_ptr<void, LibraryCloser> library(dlopen(argv[1], RTLD_NOW | RTLD_LOCAL));
        if (!library) {
            throw std::runtime_error(dlerror());
        }
        dlerror();
        void* symbol = dlsym(library.get(), "ib_get_api");
        if (const char* error = dlerror()) {
            throw std::runtime_error(error);
        }
        using GetApi = const ib_api_v1* (*)(uint32_t);
        const auto get_api = reinterpret_cast<GetApi>(symbol);  // POSIX dlsym contract.
        CHECK(get_api != nullptr && get_api(999) == nullptr);
        const auto* api = get_api(1);
        CHECK(api && api->abi_version == 1 && api->struct_size >= sizeof(*api));
        CHECK(api->create && api->destroy && api->run && api->status_message);
        ib_session* raw = nullptr;
        CHECK(api->create(3, &raw) == IB_OK);
        std::unique_ptr<ib_session, decltype(api->destroy)> session(raw, api->destroy);
        const float input[] = {1, 2, -3};
        float output[3]{};
        CHECK(api->run(session.get(), input, 3, output, 3) == IB_OK);
        CHECK(output[0] == 3 && output[1] == 6 && output[2] == -9);
        std::cout << "plugin loaded, versioned, called, destroyed before unload\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
