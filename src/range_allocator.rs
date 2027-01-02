//! Ranges of the slots of a growing buffer, handed out and given back.

use std::collections::BTreeMap;

/// Which slots of a buffer are taken. It only does the bookkeeping: the owner
/// holds the buffer and makes it at least `end()` slots large.
#[derive(Clone, Debug, Default)]
pub(crate) struct RangeAllocator {
    /// Start to length of the free ranges below `end`. None touches another
    /// one or `end`.
    free: BTreeMap<u32, u32>,
    /// Every taken slot is below it
    end: u32,
    /// Sum of the lengths in `free`
    free_slots: u32,
}

impl RangeAllocator {
    /// Takes `len` slots in a row and returns the first one: from the first
    /// free range they fit into, else at the end. No slots are at 0.
    pub(crate) fn allocate(&mut self, len: u32) -> u32 {
        if len == 0 {
            return 0;
        }
        let fits = self.free.iter().find(|&(_, &free)| free >= len);
        if let Some((&start, &free)) = fits {
            self.free.remove(&start);
            if free > len {
                self.free.insert(start + len, free - len);
            }
            self.free_slots -= len;
            return start;
        }
        let start = self.end;
        self.end += len;
        start
    }

    /// Gives back slots taken by `allocate`.
    pub(crate) fn release(&mut self, mut start: u32, mut len: u32) {
        if len == 0 {
            return;
        }
        if let Some((&before, &free)) = self.free.range(..start).next_back()
            && before + free == start
        {
            self.free.remove(&before);
            self.free_slots -= free;
            start = before;
            len += free;
        }
        if let Some(free) = self.free.remove(&(start + len)) {
            self.free_slots -= free;
            len += free;
        }
        if start + len == self.end {
            self.end = start;
        } else {
            self.free.insert(start, len);
            self.free_slots += len;
        }
    }

    /// What `end` would be after releasing `released`, a start and a length,
    /// and then allocating `len` slots. Nothing is changed. It does not wrap
    /// around where they would not fit in u32.
    #[cfg(any(
        test,
        feature = "c",
        feature = "cpp",
        feature = "python",
        feature = "js"
    ))]
    pub(crate) fn end_after(&self, released: (u32, u32), len: u32) -> u64 {
        let mut ranges = self.clone();
        ranges.release(released.0, released.1);
        let end = u64::from(ranges.end);
        if len == 0 || ranges.free.values().any(|&free| free >= len) {
            end
        } else {
            end + u64::from(len)
        }
    }

    /// How many slots are taken.
    pub(crate) fn taken(&self) -> u32 {
        self.end - self.free_slots
    }

    /// Every taken slot is below the returned one.
    pub(crate) fn end(&self) -> u32 {
        self.end
    }

    /// Whether more than half of the slots below `end` are free. An owner that
    /// then moves what it holds together and calls `reset` never needs more
    /// than twice the slots that are taken.
    pub(crate) fn is_fragmented(&self) -> bool {
        self.free_slots > self.end / 2
    }

    /// For an owner that moved what it holds together: the first `used` slots
    /// are taken, all after them are free.
    pub(crate) fn reset(&mut self, used: u32) {
        self.free.clear();
        self.free_slots = 0;
        self.end = used;
    }
}

#[cfg(test)]
mod tests {
    use super::RangeAllocator;

    #[test]
    fn freed_ranges_are_taken_again() {
        let mut ranges = RangeAllocator::default();
        assert_eq!([4, 4, 4].map(|len| ranges.allocate(len)), [0, 4, 8]);
        ranges.release(4, 4);
        assert_eq!(ranges.taken(), 8);
        // Too long for the hole, then two that fill it
        assert_eq!(ranges.allocate(5), 12);
        assert_eq!(ranges.allocate(1), 4);
        assert_eq!(ranges.allocate(3), 5);
        assert_eq!(ranges.end(), 17);
    }

    #[test]
    fn free_neighbors_join_and_the_end_comes_down() {
        let mut ranges = RangeAllocator::default();
        assert_eq!(
            [2, 2, 2, 2, 2].map(|len| ranges.allocate(len)),
            [0, 2, 4, 6, 8]
        );
        ranges.release(2, 2);
        ranges.release(6, 2);
        ranges.release(4, 2);
        assert_eq!(ranges.allocate(6), 2);
        ranges.release(2, 6);
        ranges.release(8, 2);
        assert_eq!(ranges.end(), 2);
        ranges.release(0, 2);
        assert_eq!(ranges.end(), 0);
        assert_eq!(ranges.allocate(3), 0);
    }

    #[test]
    fn empty_ranges_take_nothing() {
        let mut ranges = RangeAllocator::default();
        assert_eq!(ranges.allocate(0), 0);
        ranges.release(0, 0);
        assert_eq!(ranges.allocate(2), 0);
        ranges.release(1, 0);
        assert_eq!(ranges.end(), 2);
    }

    #[test]
    fn fragmented_once_most_below_the_end_is_free() {
        let mut ranges = RangeAllocator::default();
        ranges.allocate(4);
        ranges.allocate(2);
        ranges.allocate(2);
        ranges.release(0, 4);
        assert!(!ranges.is_fragmented(), "half free");
        ranges.release(4, 2);
        assert!(ranges.is_fragmented());
        ranges.reset(2);
        assert!(!ranges.is_fragmented());
        assert_eq!(ranges.end(), 2);
        assert_eq!(ranges.allocate(1), 2);
    }

    #[test]
    fn end_after_foresees_a_release_and_an_allocation() {
        let mut ranges = RangeAllocator::default();
        ranges.allocate(4);
        ranges.allocate(2);
        ranges.release(0, 4);
        assert_eq!(ranges.end_after((0, 0), 4), 6);
        assert_eq!(ranges.end_after((0, 0), 5), 11);
        assert_eq!(ranges.end_after((4, 2), 7), 7);
        assert_eq!(ranges.end_after((0, 0), u32::MAX), 6 + u64::from(u32::MAX));
        // Nothing was changed
        assert_eq!((ranges.taken(), ranges.end()), (2, 6));
    }
}
