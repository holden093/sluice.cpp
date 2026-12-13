#include "sumto.h"

/* 1 + 2 + ... + n; 0 for n = 0 */
long sum_to(int n) {
    long s = 0;
    for (int i = 1; i <= n; i++) s += i;
    return s;
}
