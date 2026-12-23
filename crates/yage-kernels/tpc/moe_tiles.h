// The MME expert path's tile layout (moe.rs `experts_mme`): a step's (token, slot) pairs grouped by expert into
// tiles of R = 2^shift rows, one expert per tile. Expert e's pairs fill its tiles in pair order, from tile
// sum over e' < e of ceil(count[e'] / R); unused rows of its last tile hold pair -1, and tiles past every expert's
// have expert -1. A pair is encoded t * 16 + j. tile_rows[n] counts tile n's rows in use.
#pragma once
#include "common.h"

#define YAGE_PAIR_SHIFT 4
#define YAGE_MOE_MAX_EXPERTS 512
