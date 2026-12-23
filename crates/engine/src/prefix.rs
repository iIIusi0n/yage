//! Prompt prefixes kept after their requests, so a request that continues an earlier one starts from where that one
//! stood instead of from its first token.
//!
//! An entry is what a finished request left: the tokens the target ran, their cache rows, and [`Snapshot`]s of the
//! recurrent state along the way. A new prompt resumes at the last snapshot inside the longest prefix it shares with
//! an entry; one that leaves an entry's tokens where no snapshot is takes one there ([`PrefixCache::junction`]).
//!
//! A request leaves its cache rows in its cache pages on the device ([`Rows::Device`]), which a resuming prompt reads
//! as its own first pages. When the device needs the pages, the least recently used entry's rows move to host memory
//! ([`Rows::Host`]). Entries share pages, blocks and snapshots; the budget counts host memory.

use std::collections::HashSet;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use nemochonk::CACHE_TILE;
use nemochonk::forward::PAGE_ROWS;

use crate::Snapshot;

/// Positions per block of cache rows in host memory: a divisor of the cache page, so a block lies in one page.
pub(crate) const BLOCK_ROWS: usize = 4096;
/// The shortest run of tokens worth keeping: below it the transfers cost about what the prompt does.
pub(crate) const MIN_TOKENS: usize = 1024;
/// Prompt positions between the snapshots taken while a long prompt runs.
pub(crate) const SNAPSHOT_SPACING: usize = 32768;
/// The last snapshots of an entry are kept however close they are.
const RECENT_SNAPSHOTS: usize = 4;
/// A junction's snapshot is taken at a multiple of this many positions, so the steps up to it stay that long.
const JUNCTION_GRID: usize = 64;

/// An image of a prompt: the position of its first `[IMG]` token and a hash of its pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Image {
    pub start: usize,
    pub hash: [u8; 32],
}

pub(crate) type Block = Arc<Vec<u8>>;

/// A cache page of the device that entries (and the requests resumed from them) share and only read. Dropping the
/// last reference hands the page back ([`PrefixCache::returned`]).
#[derive(Debug)]
pub(crate) struct Page {
    pub index: usize,
    returned: Arc<Mutex<Vec<usize>>>,
    /// Copies of its blocks in host memory, while something else keeps them: rows are not downloaded twice.
    copies: Mutex<[Weak<Vec<u8>>; PAGE_ROWS / BLOCK_ROWS]>,
}

/// The lock's value, poisoned or not: every value under these locks is whole between statements.
fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Page {
    /// The copy in host memory of block `block` (of the entry), if there is one.
    pub fn copy(&self, block: usize) -> Option<Block> {
        locked(&self.copies)[block % (PAGE_ROWS / BLOCK_ROWS)].upgrade()
    }

    pub fn set_copy(&self, block: usize, copy: &Block) {
        locked(&self.copies)[block % (PAGE_ROWS / BLOCK_ROWS)] = Arc::downgrade(copy);
    }
}

impl Drop for Page {
    fn drop(&mut self) {
        locked(&self.returned).push(self.index);
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Rows {
    /// In cache pages of the device: page `i` holds positions `i * PAGE_ROWS ..`.
    Device(Vec<Arc<Page>>),
    /// In host memory: [`BLOCK_ROWS`] positions per block (the last holds the tiles its tokens take).
    Host(Vec<Block>),
}

impl Rows {
    fn holds(&self, tokens: usize) -> bool {
        match self {
            Rows::Device(pages) => pages.len() == tokens.div_ceil(PAGE_ROWS),
            Rows::Host(blocks) => blocks.len() == tokens.div_ceil(BLOCK_ROWS),
        }
    }

    fn first(&self, tokens: usize) -> Rows {
        match self {
            Rows::Device(pages) => Rows::Device(pages[..tokens.div_ceil(PAGE_ROWS)].to_vec()),
            Rows::Host(blocks) => Rows::Host(blocks[..tokens.div_ceil(BLOCK_ROWS)].to_vec()),
        }
    }
}

#[derive(Debug)]
struct Entry {
    id: u64,
    tokens: Vec<u32>,
    images: Vec<Image>,
    rows: Rows,
    /// Ascending by position.
    snapshots: Vec<Arc<Snapshot>>,
    /// The positions of snapshots taken at junctions: kept however close to the others.
    junctions: Vec<usize>,
    used: u64,
}

impl Entry {
    fn on_device(&self) -> bool {
        matches!(self.rows, Rows::Device(_))
    }
}

/// Where a prompt resumes: a snapshot, the cache rows of its positions, and the entry's snapshots up to it.
#[derive(Clone, Debug)]
pub(crate) struct Hit {
    pub snapshot: Arc<Snapshot>,
    pub rows: Rows,
    pub snapshots: Vec<Arc<Snapshot>>,
    pub junctions: Vec<usize>,
}

#[derive(Debug)]
pub(crate) struct PrefixCache {
    budget: usize,
    entries: Vec<Entry>,
    clock: u64,
    returned: Arc<Mutex<Vec<usize>>>,
}

/// The tokens `prompt` shares with an entry's from the start, up to the first image that is not the same in both.
fn shared(entry: &Entry, prompt: &[u32], images: &[Image]) -> usize {
    let tokens = entry.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    let same = entry.images.iter().zip(images).take_while(|(a, b)| a == b).count();
    let next = |images: &[Image]| images.get(same).map_or(usize::MAX, |i| i.start);
    tokens.min(next(&entry.images)).min(next(images))
}

fn block_bytes(rows: usize, row_bytes: usize) -> usize {
    rows.next_multiple_of(CACHE_TILE) * row_bytes
}

impl PrefixCache {
    /// `budget` is in bytes of host memory; 0 turns the cache off.
    pub fn new(budget: usize) -> PrefixCache {
        PrefixCache { budget, entries: Vec::new(), clock: 0, returned: Arc::default() }
    }

    pub fn enabled(&self) -> bool {
        self.budget > 0
    }

    /// Takes over cache page `index` of the device, which nothing else holds.
    pub fn page(&self, index: usize) -> Arc<Page> {
        Arc::new(Page { index, returned: self.returned.clone(), copies: Mutex::default() })
    }

    /// The cache pages nothing holds any more, to free.
    pub fn returned(&self) -> Vec<usize> {
        std::mem::take(&mut *locked(&self.returned))
    }

    /// Bytes of host memory the entries hold, counting what they share once.
    pub fn bytes(&self) -> usize {
        self.bytes_of(|_| true)
    }

    fn bytes_of(&self, counted: impl Fn(&Entry) -> bool) -> usize {
        let mut seen = HashSet::new();
        let mut total = 0;
        for entry in self.entries.iter().filter(|e| counted(e)) {
            total += 4 * entry.tokens.len();
            if let Rows::Host(blocks) = &entry.rows {
                for block in blocks {
                    if seen.insert(Arc::as_ptr(block).cast::<u8>()) {
                        total += block.len();
                    }
                }
            }
            for snapshot in &entry.snapshots {
                if seen.insert(Arc::as_ptr(snapshot).cast::<u8>()) {
                    total += snapshot.bytes();
                }
            }
        }
        total
    }

    pub fn pages(&self) -> usize {
        let pages = self.entries.iter().filter_map(|e| match &e.rows {
            Rows::Device(pages) => Some(pages.iter().map(|p| p.index)),
            Rows::Host(_) => None,
        });
        pages.flatten().collect::<HashSet<_>>().len()
    }

    pub fn entries(&self) -> usize {
        self.entries.len()
    }

    /// The furthest snapshot a prompt can resume at: inside the tokens it shares with an entry, and before its last
    /// token unless the snapshot kept its logits. Of two entries as far, the one on the device.
    pub fn lookup(&mut self, prompt: &[u32], images: &[Image]) -> Option<Hit> {
        let usable =
            |s: &Snapshot, shared: usize| s.position <= shared && (s.position < prompt.len() || s.logits.is_some());
        let best = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, entry)| {
                let shared = shared(entry, prompt, images);
                let at = entry.snapshots.iter().rposition(|s| usable(s, shared))?;
                Some((entry.snapshots[at].position, entry.on_device(), entry.used, i, at))
            })
            .max()?;
        let (position, _, _, i, at) = best;
        self.clock += 1;
        let entry = &mut self.entries[i];
        entry.used = self.clock;
        Some(Hit {
            snapshot: entry.snapshots[at].clone(),
            rows: entry.rows.first(position),
            snapshots: entry.snapshots[..=at].to_vec(),
            junctions: entry.junctions.iter().copied().filter(|&j| j <= position).collect(),
        })
    }

    /// Where `prompt` leaves the tokens it shares with the entries, on the grid of junctions. 0 with no entry.
    pub fn junction(&self, prompt: &[u32], images: &[Image]) -> usize {
        let shared = self.entries.iter().map(|entry| shared(entry, prompt, images)).max().unwrap_or(0);
        shared / JUNCTION_GRID * JUNCTION_GRID
    }

    /// Keeps what a request left, dropping the entries it starts with and the least recently used over the budget.
    pub fn insert(
        &mut self,
        tokens: Vec<u32>,
        images: Vec<Image>,
        rows: Rows,
        snapshots: Vec<Arc<Snapshot>>,
        junctions: Vec<usize>,
    ) {
        let snapshots = thin(snapshots, tokens.len(), &junctions);
        if snapshots.is_empty() || !rows.holds(tokens.len()) {
            return;
        }
        self.entries.retain(|e| shared(e, &tokens, &images) < e.tokens.len());
        self.clock += 1;
        self.entries.push(Entry { id: self.clock, tokens, images, rows, snapshots, junctions, used: self.clock });
        self.trim();
    }

    /// Drops the least recently used entries while the budget is exceeded: first those in host memory.
    fn trim(&mut self) {
        while self.bytes() > self.budget {
            let oldest = self.entries.iter().enumerate().min_by_key(|(_, e)| (e.on_device(), e.used)).map(|(i, _)| i);
            match oldest {
                Some(i) => drop(self.entries.swap_remove(i)),
                None => break,
            }
        }
    }

    /// The least recently used entry on the device: its id, its tokens and pages.
    pub fn oldest_on_device(&self) -> Option<(u64, usize, Vec<Arc<Page>>)> {
        let oldest = self.entries.iter().filter(|e| e.on_device()).min_by_key(|e| e.used)?;
        self.on_device(oldest.id)
    }

    pub fn on_device(&self, id: u64) -> Option<(u64, usize, Vec<Arc<Page>>)> {
        let entry = self.entries.iter().find(|e| e.id == id)?;
        match &entry.rows {
            Rows::Device(pages) => Some((id, entry.tokens.len(), pages.clone())),
            Rows::Host(_) => None,
        }
    }

    /// Whether entry `id`, on the device, would stay within the budget in host memory with `row_bytes` per position
    /// (its blocks already copied there count as held), given that older entries there go before it.
    pub fn fits_host(&self, id: u64, row_bytes: usize) -> bool {
        let Some(entry) = self.entries.iter().find(|e| e.id == id) else { return false };
        let Rows::Device(pages) = &entry.rows else { return true };
        let end = entry.tokens.len();
        let new: usize = (0..end.div_ceil(BLOCK_ROWS))
            .filter(|&b| pages[b * BLOCK_ROWS / PAGE_ROWS].copy(b).is_none())
            .map(|b| block_bytes(BLOCK_ROWS.min(end - b * BLOCK_ROWS), row_bytes))
            .sum();
        self.bytes_of(|e| e.id == id || e.on_device() || e.used > entry.used) + new <= self.budget
    }

    /// Entry `id`'s cache rows are in host memory now, in `blocks`: it lets go of its pages.
    pub fn moved(&mut self, id: u64, blocks: Vec<Block>) {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.id == id)
            && blocks.len() == entry.tokens.len().div_ceil(BLOCK_ROWS)
        {
            entry.rows = Rows::Host(blocks);
        }
        self.trim();
    }

    pub fn remove(&mut self, id: u64) {
        self.entries.retain(|e| e.id != id);
    }
}

/// The snapshots an entry keeps: those [`SNAPSHOT_SPACING`] apart, those at `junctions`, the last [`RECENT_SNAPSHOTS`].
fn thin(mut snapshots: Vec<Arc<Snapshot>>, tokens: usize, junctions: &[usize]) -> Vec<Arc<Snapshot>> {
    snapshots.retain(|s| s.position > 0 && s.position <= tokens);
    snapshots.sort_by_key(|s| s.position);
    snapshots.dedup_by_key(|s| s.position);
    let recent = snapshots.len().saturating_sub(RECENT_SNAPSHOTS);
    let mut last = 0;
    let mut index = 0;
    snapshots.retain(|s| {
        let keep = index >= recent || s.position >= last + SNAPSHOT_SPACING || junctions.contains(&s.position);
        index += 1;
        if keep {
            last = s.position;
        }
        keep
    });
    snapshots
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(position: usize, logits: bool) -> Arc<Snapshot> {
        Arc::new(Snapshot { position, state: vec![0; 16], hidden: vec![0; 4], logits: logits.then(|| vec![0.0; 2]) })
    }

    fn block_list(tokens: usize) -> Vec<Block> {
        (0..tokens.div_ceil(BLOCK_ROWS))
            .map(|i| Arc::new(vec![0u8; tokens.min((i + 1) * BLOCK_ROWS) - i * BLOCK_ROWS]))
            .collect()
    }

    fn blocks(tokens: usize) -> Rows {
        Rows::Host(block_list(tokens))
    }

    fn held(rows: &Rows) -> usize {
        match rows {
            Rows::Device(pages) => pages.len(),
            Rows::Host(blocks) => blocks.len(),
        }
    }

    fn image(start: usize, hash: u8) -> Image {
        Image { start, hash: [hash; 32] }
    }

    #[test]
    fn resumes_at_the_last_snapshot_inside_the_shared_tokens() {
        let mut cache = PrefixCache::new(1 << 30);
        let tokens: Vec<u32> = (0..10_000).collect();
        cache.insert(
            tokens.clone(),
            Vec::new(),
            blocks(10_000),
            vec![snapshot(6000, true), snapshot(10_000, false)],
            Vec::new(),
        );

        let mut longer = tokens.clone();
        longer.extend([7, 7, 7]);
        let hit = cache.lookup(&longer, &[]).unwrap();
        assert_eq!((hit.snapshot.position, held(&hit.rows), hit.snapshots.len()), (10_000, 3, 2));
        let mut other = tokens[..7000].to_vec();
        other.extend([1, 2, 3]);
        let hit = cache.lookup(&other, &[]).unwrap();
        assert_eq!((hit.snapshot.position, held(&hit.rows), hit.snapshots.len()), (6000, 2, 1));
        assert!(cache.lookup(&tokens[..5999], &[]).is_none());
        // The whole prompt again: only a snapshot with logits chooses its next token.
        assert_eq!(cache.lookup(&tokens[..6000], &[]).unwrap().snapshot.position, 6000);
        assert_eq!(cache.lookup(&tokens, &[]).unwrap().snapshot.position, 6000);
        assert!(cache.lookup(&[9, 9, 9], &[]).is_none());
    }

    #[test]
    fn another_image_ends_the_shared_tokens() {
        let mut cache = PrefixCache::new(1 << 30);
        let tokens = vec![10u32; 9000];
        let images = vec![image(100, 1), image(5000, 2)];
        cache.insert(
            tokens.clone(),
            images.clone(),
            blocks(9000),
            vec![snapshot(4000, false), snapshot(9000, false)],
            Vec::new(),
        );
        let mut prompt = tokens.clone();
        prompt.push(11);
        assert_eq!(cache.lookup(&prompt, &images).unwrap().snapshot.position, 9000);
        assert_eq!(cache.lookup(&prompt, &[image(100, 1), image(5000, 3)]).unwrap().snapshot.position, 4000);
        assert!(cache.lookup(&prompt, &[image(100, 9), image(5000, 2)]).is_none());
    }

    #[test]
    fn a_continuation_replaces_its_entry_and_shares_its_blocks() {
        let mut cache = PrefixCache::new(1 << 30);
        let tokens: Vec<u32> = (0..8192).collect();
        cache.insert(tokens.clone(), Vec::new(), blocks(8192), vec![snapshot(8192, false)], Vec::new());
        let before = cache.bytes();
        let mut longer = tokens.clone();
        longer.extend(0..100);
        let hit = cache.lookup(&longer, &[]).unwrap();
        let Rows::Host(mut rows) = hit.rows.clone() else { panic!("in host memory") };
        rows.push(Arc::new(vec![0u8; 100]));
        let mut snapshots = hit.snapshots.clone();
        snapshots.push(snapshot(8292, false));
        cache.insert(longer.clone(), Vec::new(), Rows::Host(rows), snapshots, Vec::new());
        assert_eq!(cache.entries(), 1);
        assert_eq!(cache.bytes(), before + 4 * 100 + 100 + snapshot(1, false).bytes());
        // A prompt that leaves the entry midway makes a second one, sharing the blocks before.
        let mut branch = longer[..8192].to_vec();
        branch.extend([5; 50]);
        let hit = cache.lookup(&branch, &[]).unwrap();
        let Rows::Host(mut rows) = hit.rows.clone() else { panic!("in host memory") };
        rows.push(Arc::new(vec![0u8; 50]));
        cache.insert(branch, Vec::new(), Rows::Host(rows), hit.snapshots, Vec::new());
        assert_eq!(cache.entries(), 2);
        assert_eq!(cache.bytes(), before + 4 * 100 + 100 + snapshot(1, false).bytes() + 4 * 8242 + 50);
    }

    #[test]
    fn the_least_recently_used_entries_go_first() {
        let entry = 4 * 2000 + 2000 + snapshot(1, false).bytes();
        let mut cache = PrefixCache::new(2 * entry);
        for first in 0..3u32 {
            let tokens: Vec<u32> = (first * 10_000..first * 10_000 + 2000).collect();
            if first == 2 {
                assert!(cache.lookup(&(0..2001).collect::<Vec<u32>>(), &[]).is_some());
            }
            cache.insert(tokens, Vec::new(), blocks(2000), vec![snapshot(2000, false)], Vec::new());
        }
        assert_eq!(cache.entries(), 2);
        assert!(cache.lookup(&(0..2001).collect::<Vec<u32>>(), &[]).is_some());
        assert!(cache.lookup(&(10_000..12_001).collect::<Vec<u32>>(), &[]).is_none());

        let mut small = PrefixCache::new(100);
        small.insert((0..2000).collect(), Vec::new(), blocks(2000), vec![snapshot(2000, false)], Vec::new());
        assert_eq!((small.entries(), small.bytes()), (0, 0));
    }

    #[test]
    fn snapshots_are_thinned_but_for_the_last() {
        let all: Vec<_> = (1..=20).map(|i| snapshot(i * 10_000, false)).collect();
        let kept: Vec<_> = thin(all, 200_000, &[]).iter().map(|s| s.position).collect();
        assert_eq!(kept, [40_000, 80_000, 120_000, 160_000, 170_000, 180_000, 190_000, 200_000]);
        assert!(thin(vec![snapshot(500, false)], 400, &[]).is_empty());
    }

    #[test]
    fn a_junction_is_on_the_grid_and_its_snapshot_stays() {
        let mut cache = PrefixCache::new(1 << 30);
        let tokens: Vec<u32> = (0..10_000).collect();
        assert_eq!(cache.junction(&tokens, &[]), 0);
        cache.insert(tokens.clone(), Vec::new(), blocks(10_000), vec![snapshot(10_000, false)], Vec::new());
        // A prompt leaving at 7,000 finds no snapshot before it, and takes one at 6,976 on its way.
        let mut other = tokens[..7000].to_vec();
        other.extend(20_000..25_000);
        assert!(cache.lookup(&other, &[]).is_none());
        assert_eq!(cache.junction(&other, &[]), 6976);
        let taken: Vec<_> = [6976, 12_000, 12_001, 12_002, 12_003].map(|p| snapshot(p, false)).to_vec();
        cache.insert(other, Vec::new(), blocks(12_000), taken, vec![6976]);

        let mut third = tokens[..7000].to_vec();
        third.extend(30_000..30_010);
        let hit = cache.lookup(&third, &[]).unwrap();
        assert_eq!((hit.snapshot.position, hit.junctions.as_slice()), (6976, &[6976][..]));
        assert_eq!(cache.junction(&third, &[]), 6976);
    }

    #[test]
    fn entries_on_the_device_share_pages_and_hand_them_back() {
        let mut cache = PrefixCache::new(1 << 30);
        let tokens: Vec<u32> = (0..40_000).collect();
        let pages: Vec<_> = [7, 3, 9].map(|index| cache.page(index)).to_vec();
        cache.insert(
            tokens.clone(),
            Vec::new(),
            Rows::Device(pages),
            vec![snapshot(20_000, false), snapshot(40_000, false)],
            Vec::new(),
        );
        assert_eq!((cache.pages(), cache.bytes()), (3, 4 * 40_000 + 2 * snapshot(1, false).bytes()));
        // A prompt leaving at 20,000 reads the pages up to there; its entry shares the first.
        let mut branch = tokens[..20_000].to_vec();
        branch.extend([1; 100]);
        let hit = cache.lookup(&branch, &[]).unwrap();
        let Rows::Device(read) = hit.rows.clone() else { panic!("on the device") };
        assert_eq!(read.iter().map(|p| p.index).collect::<Vec<_>>(), [7, 3]);
        cache.insert(
            branch.clone(),
            Vec::new(),
            Rows::Device(vec![read[0].clone(), cache.page(5)]),
            hit.snapshots.clone(),
            Vec::new(),
        );
        drop((hit, read));
        assert_eq!((cache.entries(), cache.pages()), (2, 4));
        assert!(cache.returned().is_empty());
        // The older entry moves to host memory: only the pages it alone held come back.
        let (id, end, held) = cache.oldest_on_device().unwrap();
        assert_eq!((end, held.len()), (40_000, 3));
        assert!(cache.fits_host(id, 1));
        let copies = block_list(40_000);
        held[0].set_copy(0, &copies[0]);
        drop(held);
        cache.moved(id, copies);
        let mut back = cache.returned();
        back.sort_unstable();
        assert_eq!((back, cache.pages()), (vec![3, 9], 2));
        // The shared page knows its copy; the entry in host memory is found as before.
        let (other, _, held) = cache.oldest_on_device().unwrap();
        assert!(held[0].copy(0).is_some() && held[0].copy(1).is_none() && other != id);
        drop(held);
        let mut longer = tokens.clone();
        longer.push(0);
        let Rows::Host(read) = cache.lookup(&longer, &[]).unwrap().rows else { panic!("in host memory") };
        assert_eq!(read.len(), 10);

        assert!(matches!(cache.lookup(&tokens[..20_050], &[]).unwrap().rows, Rows::Device(_)));
        cache.remove(other);
        assert_eq!((cache.returned().len(), cache.pages(), cache.entries()), (2, 0, 1));
        // An entry that does not fit host memory is not moved there.
        let mut small = PrefixCache::new(4 * 2000 + snapshot(1, false).bytes() + 100);
        small.insert(
            (0..2000).collect(),
            Vec::new(),
            Rows::Device(vec![small.page(1)]),
            vec![snapshot(2000, false)],
            Vec::new(),
        );
        let (id, ..) = small.oldest_on_device().unwrap();
        assert!(!small.fits_host(id, 1) && small.fits_host(id, 0));
    }
}
