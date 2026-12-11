#include <stdio.h>
#include "sumto.h"

int main(void) {
    if (sum_to(1) != 0 || sum_to(3) != 3) {
        puts("FAIL");
        return 1;
    }
    puts("ok");
    return 0;
}
