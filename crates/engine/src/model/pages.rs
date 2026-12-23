//! The cache pages of the pool: which sequence holds which, and the free ones.

use nemochonk::forward::pages;

use super::{Model, PAD_PAGE};
use crate::{Error, Result};

impl Model {
    pub fn free_pages(&self) -> usize {
        self.free_pages.len()
    }

    /// Cache pages in all, the padding sequence's aside.
    pub fn cache_pages(&self) -> usize {
        self.pool.pages - 1
    }

    /// The pages sequence `seq` still needs to hold positions `..end`.
    pub fn pages_needed(&self, seq: usize, end: usize) -> usize {
        pages(end).saturating_sub(self.sequences.get(seq).map_or(0, |s| s.pages.len()))
    }

    /// Makes sequence `seq` hold pages for positions `..end` (taking free pages); fails when too few are free.
    pub fn reserve(&mut self, seq: usize, end: usize) -> Result<()> {
        self.check_seq(seq)?;
        let needed = self.pages_needed(seq, end);
        if needed > self.free_pages.len() {
            return Err(Error::Request(format!(
                "sequence {seq} needs {needed} more cache pages for {end} tokens, {} are free",
                self.free_pages.len()
            )));
        }
        let taken = self.free_pages.split_off(self.free_pages.len() - needed);
        self.sequences[seq].pages.extend(taken.into_iter().rev());
        Ok(())
    }

    /// Frees the cache pages sequence `seq` holds itself (not those lent to it).
    pub fn release(&mut self, seq: usize) -> Result<()> {
        let held = self.take_pages(seq)?;
        self.free_pages.extend(held.into_iter().rev());
        Ok(())
    }

    /// Gives sequence `seq`, which holds no pages, `pages` as its first: pages somebody else answers for, which it
    /// reads and never writes or frees. After [`Model::resume`] the MTP layer rewrites the cache row of the last
    /// resumed position, so lend only pages that end before that row.
    pub fn lend(&mut self, seq: usize, pages: &[usize]) -> Result<()> {
        self.check_seq(seq)?;
        let mut sorted = pages.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let valid = |&p: &usize| p < self.pool.pages && p != PAD_PAGE && !self.free_pages.contains(&p);
        if !self.sequences[seq].pages.is_empty() || sorted.len() != pages.len() || !pages.iter().all(valid) {
            return Err(Error::Request(format!("sequence {seq} cannot take the cache pages {pages:?}")));
        }
        let sequence = &mut self.sequences[seq];
        sequence.pages = pages.to_vec();
        sequence.lent = pages.len();
        Ok(())
    }

    /// Takes the cache pages sequence `seq` holds itself without freeing them: the caller answers for them from here
    /// on ([`Model::return_pages`]).
    pub fn take_pages(&mut self, seq: usize) -> Result<Vec<usize>> {
        self.check_seq(seq)?;
        let sequence = &mut self.sequences[seq];
        let lent = std::mem::take(&mut sequence.lent);
        let mut pages = std::mem::take(&mut sequence.pages);
        Ok(pages.split_off(lent))
    }

    pub fn return_pages(&mut self, pages: impl IntoIterator<Item = usize>) {
        for page in pages {
            let held = self.sequences.iter().any(|s| s.pages.contains(&page));
            if page < self.pool.pages && page != PAD_PAGE && !held && !self.free_pages.contains(&page) {
                self.free_pages.push(page);
            }
        }
    }
}
