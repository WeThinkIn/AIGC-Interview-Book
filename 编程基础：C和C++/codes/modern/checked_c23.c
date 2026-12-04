#include <limits.h>
#include <stdckdint.h>
#include <stdio.h>

int main(void) {
    int result = 0;
    if (ckd_add(&result, 2, 3) || result != 5) {
        return 1;
    }
    if (!ckd_add(&result, INT_MAX, 1)) {
        return 1;
    }
    if (!ckd_mul(&result, INT_MAX, 2)) {
        return 1;
    }
    if (ckd_mul(&result, 0, INT_MAX) || result != 0) {
        return 1;
    }
    puts("C23 checked addition and multiplication passed");
    return 0;
}
