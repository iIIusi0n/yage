//! Images: the vision encoder and the embedding rows a prompt takes at its `[IMG]` tokens.

use half::bf16;
use nemochonk::Vision;
use nemochonk::forward::IMAGE_ROW;
use nemochonk::image::Pixels;
use nemochonk::vision::Encoding;

use super::{Model, Sequence};
use crate::{Error, Result};

impl Model {
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Compile the vision encoder's recipes for every image size. `progress` gets (recipe, seconds).
    pub fn warm_up_vision(&mut self, progress: impl FnMut(&str, f64)) -> Result<()> {
        let Some(vision) = self.vision.as_mut() else { return Ok(()) };
        vision.warm_up(progress)?;
        let bytes = vision.workspace_bytes();
        self.grow_workspace(bytes, "the vision encoder")
    }

    /// Starts the vision encoder on an image; [`Model::advance_image`] runs it. One image at a time.
    pub fn begin_image(&mut self, pixels: &Pixels) -> Result<Encoding> {
        let no_vision = || Error::Request("this model has no vision encoder: images are not supported".into());
        if !self.serving {
            self.vision.as_mut().ok_or_else(no_vision)?.prepare(pixels.patches(), |_, _| {})?;
            let bytes = self.vision.as_ref().map_or(0, Vision::workspace_bytes);
            self.grow_workspace(bytes, "the vision encoder")?;
        }
        let vision = self.vision.as_ref().ok_or_else(no_vision)?;
        Ok(vision.begin(&self.stream, &mut self.transfer, self.workspace.as_ref(), pixels)?)
    }

    /// Runs the rest of an image's encoding, or when `busy` only its next piece (other steps may run in between).
    /// Returns the image's embedding rows once done: `[rows, D]` in token order, the inputs at its `[IMG]` tokens.
    pub fn advance_image(&mut self, job: &mut Encoding, busy: bool) -> Result<Option<Vec<bf16>>> {
        let vision = self.vision.as_ref().expect("an encoding comes from the vision encoder");
        let layers = if busy { vision.piece(job) } else { usize::MAX };
        if vision.advance(&self.stream, self.workspace.as_ref(), job, layers)? {
            return Ok(None);
        }
        Ok(Some(vision.finish(&self.stream, &mut self.transfer, self.workspace.as_ref(), job)?))
    }

    /// The embedding rows of an image: [`Model::begin_image`] and [`Model::advance_image`] to the end.
    pub fn encode_image(&mut self, pixels: &Pixels) -> Result<Vec<bf16>> {
        let mut job = self.begin_image(pixels)?;
        Ok(self.advance_image(&mut job, false)?.expect("the whole encoding"))
    }

    /// Gives sequence `seq` its prompt's image rows: row `i` is the input at position `positions[i]` (ascending).
    pub fn set_image_rows(&mut self, seq: usize, positions: Vec<usize>, rows: Vec<bf16>) -> Result<()> {
        self.check_seq(seq)?;
        if rows.len() != positions.len() * self.cfg.dim || !positions.is_sorted_by(|a, b| a < b) {
            return Err(Error::Request(format!("{} image rows for {} positions", rows.len(), positions.len())));
        }
        let s = &mut self.sequences[seq];
        (s.image_positions, s.image_rows) = (positions, rows);
        Ok(())
    }

    /// A prompt chunk's ids with the sequence's image rows marked ([`IMAGE_ROW`]) and uploaded; `None` without any.
    pub(super) fn image_ids(&mut self, seq: usize, tokens: &[u32], position: usize) -> Result<Option<Vec<u32>>> {
        let Sequence { image_positions: positions, image_rows, .. } = &self.sequences[seq];
        let first = positions.partition_point(|&p| p < position);
        let end = positions.partition_point(|&p| p < position + tokens.len());
        if first == end {
            return Ok(None);
        }
        let d = self.cfg.dim;
        let (start, last) = (positions[first], positions[end - 1]);
        let mut rows = vec![bf16::ZERO; (last + 1 - start) * d];
        let mut ids = tokens.to_vec();
        for (i, &p) in positions[first..end].iter().enumerate() {
            rows[(p - start) * d..][..d].copy_from_slice(&image_rows[(first + i) * d..][..d]);
            ids[p - position] = IMAGE_ROW as u32;
        }
        let offset = ((start - position) * d * 2) as u64;
        self.transfer.upload(&self.stream, bytemuck::cast_slice(&rows), &self.scratch["image"], offset)?;
        Ok(Some(ids))
    }
}
