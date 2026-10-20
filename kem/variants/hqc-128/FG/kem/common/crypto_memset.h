
#ifndef HQC_CRYPTO_MEMSET_H
#define HQC_CRYPTO_MEMSET_H

#include <stddef.h>

extern void *(*volatile memset_volatile)(void *, int, size_t);

#define memset_zero(ptr, len) memset_volatile((ptr), 0, (len))

#endif
