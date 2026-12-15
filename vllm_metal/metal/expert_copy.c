// SPDX-License-Identifier: Apache-2.0
// Copies experts from the mapped checkpoint into pool slots on several cores.
//
// A decoded token needs up to 40 such copies, each of a few megabytes and each
// waited for. Handing the tasks to Python threads took longer than copying.
// Needs no MLX and no Metal, so any clang builds it: see `build` in
// expert_copy.py.

#include <dispatch/dispatch.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

enum { PIECE = 256 << 10, PAGE = 16 << 10 };

// Reading through the mapping, absent pages come from the SSD in small faults;
// large reads take less than half the time. But to ask whether pages are in
// memory takes a third as long as copying them, so that is only done after a
// piece took SLOW_NS, until CHECKS pieces in a row were in memory. From memory
// a piece takes some 20 us.
enum { SLOW_NS = 200000, CHECKS = 64 };
static _Atomic int checks_left = 0;

// What Python passes, as rows of int64: two addresses and a size.
typedef struct {
  int64_t source;
  int64_t target;
  int64_t size;
} Range;

// A mapped file: its addresses and a descriptor of it.
typedef struct {
  int64_t start;
  int64_t end;
  int64_t file;
} Mapping;

typedef struct {
  Range range;
  // The file to read the piece from, or -1 to copy it from `range.source`.
  int64_t file;
  int64_t offset;
} Piece;

typedef struct {
  dispatch_group_t group;
  int64_t count;
  _Atomic int64_t next;
  Piece pieces[];
} Copy;

// The mapping to read a piece from, or NULL if it is in memory, judged by its
// last page: the first one may be there only because the piece before it was
// just read. Only ever asked on one thread: on many, the kernel's lock costs
// more than the copies.
static const Mapping* absent(const Range* piece, const Mapping* mappings,
                             int64_t count) {
  for (int64_t i = 0; i < count; i++) {
    if (piece->source < mappings[i].start || piece->source >= mappings[i].end)
      continue;
    char page = 0;
    int64_t last = (piece->source + piece->size - 1) & ~(int64_t)(PAGE - 1);
    if (mincore((void*)last, 1, &page) == 0 && (page & MINCORE_INCORE)) {
      atomic_fetch_sub(&checks_left, 1);
      return NULL;
    }
    atomic_store(&checks_left, CHECKS);
    return &mappings[i];
  }
  return NULL;
}

static void copy_piece(const Piece* piece) {
  const Range* range = &piece->range;
  int64_t done = 0;
  while (piece->file >= 0 && done < range->size) {
    ssize_t n = pread((int)piece->file, (char*)range->target + done,
                      range->size - done, piece->offset + done);
    if (n <= 0) break;  // left to the mapping
    done += n;
  }
  if (done == range->size) return;
  uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  memcpy((char*)range->target + done, (const char*)range->source + done,
         range->size - done);
  if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start > SLOW_NS)
    atomic_store(&checks_left, CHECKS);
}

static void work(void* context) {
  Copy* copy = context;
  int64_t i;
  while ((i = atomic_fetch_add(&copy->next, 1)) < copy->count)
    copy_piece(&copy->pieces[i]);
}

// Start copying on up to `threads` other threads. Every result must be given
// to expert_copy_finish. NULL if there is no memory.
void* expert_copy_start(const Range* ranges, int64_t count, int64_t threads,
                        const Mapping* mappings, int64_t mapping_count) {
  int64_t most = 0;
  for (int64_t i = 0; i < count; i++)
    most += (ranges[i].size + PIECE - 1) / PIECE;
  Copy* copy = malloc(sizeof(Copy) + most * sizeof(Piece));
  if (!copy) return NULL;
  copy->group = dispatch_group_create();
  atomic_init(&copy->next, 0);
  int64_t pieces = 0;
  for (int64_t i = 0; i < count;) {
    Range range = ranges[i++];
    // Neighbours in the file that are neighbours in memory, too.
    while (i < count && ranges[i].source == range.source + range.size &&
           ranges[i].target == range.target + range.size)
      range.size += ranges[i++].size;
    for (int64_t at = 0; at < range.size; at += PIECE) {
      int64_t left = range.size - at;
      Piece* piece = &copy->pieces[pieces++];
      piece->range = (Range){range.source + at, range.target + at,
                             left < PIECE ? left : PIECE};
      const Mapping* mapping =
          atomic_load(&checks_left) > 0
              ? absent(&piece->range, mappings, mapping_count)
              : NULL;
      piece->file = mapping ? mapping->file : -1;
      piece->offset = mapping ? piece->range.source - mapping->start : 0;
    }
  }
  copy->count = pieces;
  dispatch_queue_t queue =
      dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
  for (int64_t i = 0; i < threads && i < pieces; i++)
    dispatch_group_async_f(copy->group, queue, copy, work);
  return copy;
}

// Help with what is left, wait for the rest, free `handle`.
void expert_copy_finish(void* handle) {
  Copy* copy = handle;
  work(copy);
  dispatch_group_wait(copy->group, DISPATCH_TIME_FOREVER);
  dispatch_release(copy->group);
  free(copy);
}
