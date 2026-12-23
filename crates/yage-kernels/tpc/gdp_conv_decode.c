// Small windows use the single-row loop, keeping the four-row SiLU body out of the instruction cache.
#define YAGE_CONV_DECODE
#include "gdp_conv.c"
