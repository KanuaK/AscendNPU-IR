//===- BufferLifetimes.h - Buffer storage lifetimes ---------*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TRANSFORMS_MEMORY_BUFFERLIFETIMES_H
#define BISHENGIR_TRANSFORMS_MEMORY_BUFFERLIFETIMES_H

#include "mlir/IR/Value.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <optional>
#include <utility>

namespace bishengir::memory {

/// One buffer and the alloc/free times that belong to that buffer.
/// These times are not rewritten to the start and end of a merged span.
struct BufferLifetime {
  mlir::Value buffer;
  int64_t allocTime = -1;
  int64_t freeTime = -1;
};

/// Occupied instruction positions, stored as disjoint closed intervals.
/// Adjacent lives are coalesced. Each span keeps every buffer at its first
/// and last position, with that buffer's original opposite endpoint. Buffers
/// strictly inside a span may be discarded. Only at a span boundary is the
/// complete set of live buffers available for an in-place decision.
class BufferLifetimes {
public:
  /// Add a buffer's closed interval [allocTime, freeTime].
  void append(mlir::Value buffer, int64_t allocTime, int64_t freeTime) {
    Interval interval;
    interval.start = allocTime;
    interval.end = freeTime;
    interval.buffersTouchingStart.push_back(Endpoint{buffer, freeTime});
    interval.buffersTouchingEnd.push_back(Endpoint{buffer, allocTime});
    insertInterval(std::move(interval));
  }

  /// Union the occupied intervals of two storage entries.
  void append(const BufferLifetimes &other) {
    if (this == &other)
      return;
    for (const auto &entry : other.byStart)
      insertInterval(entry.second);
  }

  /// Exchange the two trees. No interval is copied.
  void swap(BufferLifetimes &other) { std::swap(byStart, other.byStart); }

  bool empty() const { return byStart.empty(); }

  /// Representative for a nonempty, memory-unique entry.
  mlir::Value frontBuffer() const {
    const Interval &interval = byStart.begin()->second;
    if (!interval.buffersTouchingStart.empty())
      return interval.buffersTouchingStart.front().buffer;
    return interval.buffersTouchingEnd.front().buffer;
  }

  /// Call `fn` once per stored buffer, in order of interval start.
  /// A buffer listed in both `started` and `ended` fills the whole interval
  /// and is reported only from `started`.
  template <typename Fn> void forEach(Fn &&fn) const {
    for (const auto &entry : byStart) {
      const Interval &interval = entry.second;
      for (const Endpoint &ep : interval.buffersTouchingStart)
        fn(BufferLifetime{ep.buffer, interval.start, ep.otherTime});
      for (const Endpoint &ep : interval.buffersTouchingEnd) {
        // Same buffer as the `started` entry: alloc time is this start.
        if (ep.otherTime == interval.start)
          continue;
        fn(BufferLifetime{ep.buffer, ep.otherTime, interval.end});
      }
    }
  }

  /// Same walk as `allOf`. `atHead` is true when the buffer's alloc time is
  /// the merged interval start. `atTail` is true when its free time is the
  /// merged interval end. A buffer that fills the interval is both.
  template <typename Fn> bool allOfEndpoints(Fn &&fn) const {
    for (const auto &entry : byStart) {
      const Interval &interval = entry.second;
      for (const Endpoint &ep : interval.buffersTouchingStart) {
        bool atTail = ep.otherTime == interval.end;
        if (!fn(BufferLifetime{ep.buffer, interval.start, ep.otherTime},
                /*atHead=*/true, atTail))
          return false;
      }
      for (const Endpoint &ep : interval.buffersTouchingEnd) {
        // Already reported from `started` when the buffer fills the interval.
        if (ep.otherTime == interval.start)
          continue;
        if (!fn(BufferLifetime{ep.buffer, ep.otherTime, interval.end},
                /*atHead=*/false, /*atTail=*/true))
          return false;
      }
    }
    return true;
  }

  /// True when `fn` returns true for every stored buffer. Stops at the first
  /// false result. Same buffer order as `forEach`.
  template <typename Fn> bool allOf(Fn &&fn) const {
    return allOfEndpoints([&](BufferLifetime life, bool /*atHead*/,
                              bool /*atTail*/) { return fn(life); });
  }

  /// Find a retained endpoint owner by its SSA value.
  std::optional<BufferLifetime> find(mlir::Value buffer) const {
    std::optional<BufferLifetime> found;
    forEach([&](BufferLifetime life) {
      if (!found && life.buffer == buffer)
        found = life;
    });
    return found;
  }

  /// Closed intervals intersect even if only one instruction is in common.
  bool intersects(const BufferLifetimes &other) const {
    return anyOverlap(other, [](const Interval &, const Interval &, int64_t,
                                int64_t) { return true; });
  }

  llvm::SmallVector<std::pair<int64_t, int64_t>>
  timeOverlaps(const BufferLifetimes &other) const {
    llvm::SmallVector<std::pair<int64_t, int64_t>> overlaps;
    anyOverlap(other,
               [&](const Interval &, const Interval &, int64_t lo, int64_t hi) {
                 overlaps.emplace_back(lo, hi);
                 return false;
               });
    return overlaps;
  }

  /// Two allocations may share an address at a common endpoint if the caller
  /// approves every live pair. For an interior point the coalesced span may
  /// have lost owners, so an approval based only on its retained buffers is
  /// insufficient.
  bool hasReuseConflict(
      const BufferLifetimes &other,
      llvm::function_ref<bool(mlir::Value, mlir::Value)> canInplace) const {
    return anyOverlap(other, [&](const Interval &lhs, const Interval &rhs,
                                 int64_t lo, int64_t hi) {
      if (lo != hi || (lo != lhs.start && lo != lhs.end) ||
          (lo != rhs.start && lo != rhs.end))
        return true;
      const auto &left =
          lo == lhs.start ? lhs.buffersTouchingStart : lhs.buffersTouchingEnd;
      const auto &right =
          lo == rhs.start ? rhs.buffersTouchingStart : rhs.buffersTouchingEnd;
      for (const Endpoint &a : left)
        for (const Endpoint &b : right)
          if (!canInplace(a.buffer, b.buffer))
            return true;
      return false;
    });
  }

  /// Retained endpoint owners whose individual lifetimes include this time.
  llvm::SmallVector<BufferLifetime> buffersAt(int64_t time) const {
    llvm::SmallVector<BufferLifetime> lives;
    auto it = byStart.upper_bound(time);
    if (it == byStart.begin())
      return lives;
    --it;
    const Interval &interval = it->second;
    if (interval.end < time)
      return lives;
    for (const Endpoint &ep : interval.buffersTouchingStart) {
      if (time <= ep.otherTime)
        lives.push_back(
            BufferLifetime{ep.buffer, interval.start, ep.otherTime});
    }
    for (const Endpoint &ep : interval.buffersTouchingEnd) {
      // Already reported from `started` when the buffer fills the interval.
      if (ep.otherTime == interval.start)
        continue;
      if (ep.otherTime <= time)
        lives.push_back(BufferLifetime{ep.buffer, ep.otherTime, interval.end});
    }
    return lives;
  }

private:
  /// One buffer tied to an interval endpoint.
  /// In `buffersTouchingStart`, `otherTime` is the buffer's free time.
  /// In `buffersTouchingEnd`, `otherTime` is the buffer's alloc time.
  struct Endpoint {
    mlir::Value buffer;
    int64_t otherTime = -1;
  };

  struct Interval {
    int64_t start = -1;
    int64_t end = -1;
    llvm::SmallVector<Endpoint, 1> buffersTouchingStart;
    llvm::SmallVector<Endpoint, 1> buffersTouchingEnd;
  };

  template <typename Predicate>
  bool anyOverlap(const BufferLifetimes &other, Predicate predicate) const {
    auto a = byStart.begin();
    auto b = other.byStart.begin();
    while (a != byStart.end() && b != other.byStart.end()) {
      const Interval &lhs = a->second;
      const Interval &rhs = b->second;
      int64_t lo = std::max(lhs.start, rhs.start);
      int64_t hi = std::min(lhs.end, rhs.end);
      if (lo <= hi && predicate(lhs, rhs, lo, hi))
        return true;
      if (lhs.end < rhs.end)
        ++a;
      else
        ++b;
    }
    return false;
  }

  static bool touches(int64_t end, int64_t start) {
    return end >= start || end + 1 == start;
  }

  /// Key = interval start. Nodes do not touch, so the key is unique.
  std::map<int64_t, Interval> byStart;

  /// True when `eps` already lists `buffer`. The list is the buffers that
  /// touch one endpoint, so it stays short and a scan is enough.
  static bool containsBuffer(const llvm::SmallVectorImpl<Endpoint> &eps,
                             mlir::Value buffer) {
    for (const Endpoint &ep : eps)
      if (ep.buffer == buffer)
        return true;
    return false;
  }

  static void appendNew(llvm::SmallVectorImpl<Endpoint> &dst,
                        const llvm::SmallVectorImpl<Endpoint> &src) {
    for (const Endpoint &ep : src)
      if (!containsBuffer(dst, ep.buffer))
        dst.push_back(ep);
  }

  /// Fold `src` into `dst` in place. `src` starts at or after `dst`, so
  /// `dst.start` (the map key) does not change. No new `Interval` is built.
  /// A buffer is kept only when it still touches the union's start or end.
  static void absorb(Interval &dst, Interval &&src) {
    if (src.start == dst.start)
      appendNew(dst.buffersTouchingStart, src.buffersTouchingStart);
    if (src.end > dst.end) {
      dst.end = src.end;
      dst.buffersTouchingEnd = std::move(src.buffersTouchingEnd);
    } else if (src.end == dst.end) {
      appendNew(dst.buffersTouchingEnd, src.buffersTouchingEnd);
    }
  }

  /// Insert `incoming` and absorb every stored node it touches.
  ///
  /// Stored nodes do not touch each other, so the new interval meets at most
  /// one node on the left and a run of nodes on the right. The surviving node
  /// is always the one whose start is the union start; the others are erased.
  void insertInterval(Interval incoming) {
    // lower_bound: first node whose start is >= incoming.start, or end().
    auto it = byStart.lower_bound(incoming.start);
    if (it != byStart.end() && it->first == incoming.start) {
      // This start is already a key. Fold into that node.
      absorb(it->second, std::move(incoming));
    } else if (it != byStart.begin() &&
               touches(std::prev(it)->second.end, incoming.start)) {
      it = std::prev(it);
      absorb(it->second, std::move(incoming));
    } else {
      int64_t start = incoming.start;
      // emplace_hint inserts just before `it` and returns the new node.
      it = byStart.emplace_hint(it, start, std::move(incoming));
    }

    // Nodes with a later start. Absorbing one does not change this key.
    // Erasing `next` leaves `it` valid.
    auto next = std::next(it);
    while (next != byStart.end() &&
           touches(it->second.end, next->second.start)) {
      absorb(it->second, std::move(next->second));
      byStart.erase(next);
      next = std::next(it);
    }
  }
};

} // namespace bishengir::memory

#endif // BISHENGIR_TRANSFORMS_MEMORY_BUFFERLIFETIMES_H
