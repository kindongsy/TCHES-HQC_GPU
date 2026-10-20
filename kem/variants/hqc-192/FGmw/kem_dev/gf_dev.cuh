#define gf_carryless_mul hqc3_gf_carryless_mul
#define gf_generate hqc3_gf_generate
#define gf_inverse hqc3_gf_inverse
#define gf_mul hqc3_gf_mul
#define gf_reduce hqc3_gf_reduce
#define gf_square hqc3_gf_square

__device__ static uint16_t gf_reduce(uint16_t x);
__device__ void gf_carryless_mul(uint8_t *c, uint8_t a, uint8_t b);

/* * @brief Generates exp and log lookup tables of GF(2^8). */
__device__ void gf_generate(uint16_t *exp, uint16_t *log, const int16_t m) {
    uint16_t elt = 1;
    uint16_t alpha = 2;
    uint16_t gf_poly = PARAM_GF_POLY;

    for (size_t i = 0; i < (1U << m) - 1; ++i) {
        exp[i] = elt;
        log[elt] = i;

        elt *= alpha;
        if (elt >= 1 << m)
            elt ^= gf_poly;
    }

    exp[(1 << m) - 1] = 1;
    exp[1 << m] = 2;
    exp[(1 << m) + 1] = 4;
    log[0] = 0;
}

__device__ static const uint8_t gf_reduction_taps[] = {4, 3, 2};

/* * @brief Reduce a polynomial modulo PARAM_GF_POLY in GF(2^8). */
__device__ uint16_t gf_reduce(uint16_t x) {
    uint64_t mod;
    const int reduction_steps = 2;
    const size_t gf_reduction_tap_count = 3;

    for (int i = 0; i < reduction_steps; ++i) {
        mod = x >> PARAM_M;
        x &= (1 << PARAM_M) - 1;
        x ^= mod;

        uint16_t z1 = 0;
        for (size_t j = gf_reduction_tap_count; j; --j) {
            uint16_t z2 = gf_reduction_taps[j - 1];
            uint16_t dist = z2 - z1;
            mod <<= dist;
            x ^= mod;
            z1 = z2;
        }
    }

    return x;
}

/* * Carryless multiplication of two polynomials a and b. */
__device__ void gf_carryless_mul(uint8_t *c, uint8_t a, uint8_t b) {
    uint16_t h = 0, l = 0, g, u[4];
    u[0] = 0;
    u[1] = b & ((1UL << 7) - 1UL);
    u[2] = u[1] << 1;
    u[3] = u[2] ^ u[1];

    g = 0;
    uint16_t tmp1 = a & 3;

    for (int i = 0; i < 4; i++) {
        uint32_t tmp2 = tmp1 - i;
        g ^= (u[i] & -(1 - ((tmp2 | -tmp2) >> 31)));
    }

    l = g;
    h = 0;

    for (uint8_t i = 2; i < 8; i += 2) {
        g = 0;
        uint16_t tmp3 = (a >> i) & 3;
        for (int j = 0; j < 4; ++j) {
            uint32_t tmp2 = tmp3 - j;
            g ^= (u[j] & -(1 - ((tmp2 | -tmp2) >> 31)));
        }

        l ^= g << i;
        h ^= g >> (8 - i);
    }

    uint16_t mask = (-((b >> 7) & 1));
    l ^= ((a << 7) & mask);
    h ^= ((a >> (1)) & mask);

    c[0] = l;
    c[1] = h;
}

/* * Multiplies two elements of GF(2^GF_M). */
__device__ uint16_t gf_mul(uint16_t a, uint16_t b) {
    uint8_t c[2] = {0};
    gf_carryless_mul(c, (uint8_t)a, (uint8_t)b);
    uint16_t tmp = (uint16_t)(c[0] ^ (c[1] << 8));
    return gf_reduce(tmp);
}

/* * Squares an element of GF(2^GF_M). */
__device__ uint16_t gf_square(uint16_t a) {
    uint32_t b = a;
    uint32_t s = b & 1;
    for (size_t i = 1; i < PARAM_M; ++i) {
        b <<= 1;
        s ^= b & (1 << 2 * i);
    }

    return gf_reduce(s);
}

__device__ uint16_t gf_inverse(uint16_t a) {
    uint16_t inv = a;
    uint16_t tmp1, tmp2;

    inv = gf_square(a);
    tmp1 = gf_mul(inv, a);
    inv = gf_square(inv);
    tmp2 = gf_mul(inv, tmp1);
    tmp1 = gf_mul(inv, tmp2);
    inv = gf_mul(tmp1, inv);
    inv = gf_square(inv);
    inv = gf_square(inv);
    inv = gf_square(inv);
    inv = gf_mul(inv, tmp2);
    inv = gf_square(inv);
    return inv;
}
