#include <iostream>
#include <memory>

#include "check.hpp"

class Backend {
public:
    virtual ~Backend() = default;
    virtual int run(int input) const = 0;
};

class CpuBackend final : public Backend {
public:
    int run(int input) const override { return input; }
};

int main() {
    std::unique_ptr<Backend> backend = std::make_unique<CpuBackend>();
    CHECK(backend->run(42) == 42);
    CHECK(dynamic_cast<CpuBackend*>(backend.get()) != nullptr);
    std::cout << "virtual dispatch, RTTI and polymorphic destruction passed\n";
}
