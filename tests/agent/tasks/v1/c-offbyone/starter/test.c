#include <stdio.h>
#include "sumto.h"

int main(void) {
    if (sum_to(1) != 1 || sum_to(3) != 6) {
        puts("FAIL");
        return 1;
    }
    puts("ok");
    return 0;
}
