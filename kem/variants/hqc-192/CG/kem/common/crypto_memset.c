#include <string.h>

void *(*volatile memset_volatile)(void *, int, size_t) = memset;
