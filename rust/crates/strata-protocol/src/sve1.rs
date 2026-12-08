use std::io::{Read, Write};

use crate::{ProtocolError, Result};

/// Magic header for Strata vision embedding records ("SVE1" little-endian = 0x31455653).
pub const SVE1_MAGIC: u32 = 0x3145_5653;

#[derive(Debug, Clone, PartialEq)]
pub struct Sve1Record {
    pub n_tok: i32,
    pub nx: i32,
    pub ny: i32,
    pub width: i32,
    pub embd: Vec<f32>,
}

impl Sve1Record {
    pub fn new(n_tok: i32, nx: i32, ny: i32, width: i32, embd: Vec<f32>) -> Result<Self> {
        let expected = (n_tok as usize)
            .checked_mul(width as usize)
            .ok_or_else(|| ProtocolError::InvalidRecord("dimension overflow".into()))?;
        if n_tok < 0 || nx < 0 || ny < 0 || width < 0 || embd.len() != expected {
            return Err(ProtocolError::InvalidRecord(format!(
                "invalid SVE1 dimensions n_tok={n_tok} nx={nx} ny={ny} width={width} embd_len={}",
                embd.len()
            )));
        }
        Ok(Self {
            n_tok,
            nx,
            ny,
            width,
            embd,
        })
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> Result<()> {
        w.write_all(&SVE1_MAGIC.to_le_bytes())?;
        w.write_all(&self.n_tok.to_le_bytes())?;
        w.write_all(&self.nx.to_le_bytes())?;
        w.write_all(&self.ny.to_le_bytes())?;
        w.write_all(&self.width.to_le_bytes())?;
        for &v in &self.embd {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn read_from<R: Read>(r: &mut R) -> Result<Self> {
        let mut hdr = [0u8; 20];
        r.read_exact(&mut hdr)?;
        let magic = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        if magic != SVE1_MAGIC {
            return Err(ProtocolError::InvalidRecord(format!(
                "bad SVE1 magic: 0x{magic:08x}"
            )));
        }
        let n_tok = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
        let nx = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
        let ny = i32::from_le_bytes(hdr[12..16].try_into().unwrap());
        let width = i32::from_le_bytes(hdr[16..20].try_into().unwrap());
        if n_tok < 0 || width < 0 {
            return Err(ProtocolError::InvalidRecord(
                "negative SVE1 dimensions".into(),
            ));
        }
        let count = (n_tok as usize)
            .checked_mul(width as usize)
            .ok_or_else(|| ProtocolError::InvalidRecord("SVE1 size overflow".into()))?;
        let mut raw = vec![0u8; count * 4];
        r.read_exact(&mut raw)?;
        let embd = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Ok(Self {
            n_tok,
            nx,
            ny,
            width,
            embd,
        })
    }
}
