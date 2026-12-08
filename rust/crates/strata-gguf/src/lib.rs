//! Zero-copy GGUF v2/v3 reader, writer, and multi-shard splicer supporting all GGML + Strata types.

pub mod reader;
pub mod sharded;
pub mod types;
pub mod writer;

pub use reader::GgufFile;
pub use sharded::{discover_shards, ShardedGguf};
pub use types::{ggml_type_name, GgmlType, GgufError, MetaValue, Result, TensorInfo};
pub use writer::GgufWriter;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    #[test]
    fn roundtrip_writer_and_reader() {
        let dir = std::env::temp_dir().join(format!("strata_gguf_rt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("test.gguf");

        let mut w = GgufWriter::new("bailingmoe3_loop");
        w.add_string("general.name", "synthetic-test");
        w.add_u32("bailingmoe3_loop.block_count", 20);
        w.add_u32("bailingmoe3_loop.embedding_length", 2048);
        w.add_f32("bailingmoe3_loop.rope.freq_base", 600000.0);
        w.add_i32_array("dflash.target_layer_ids", &[4, 8, 12, 16, 22]);
        w.add_tensor_f32("norm.weight", vec![4], &[1.0, 2.0, 3.0, 4.0]);
        w.add_tensor_f16_from_f32("proj.weight", vec![2, 2], &[0.5, -1.0, 2.0, 4.0]);
        w.write_to_file(&p).unwrap();

        let g = GgufFile::open(&p).unwrap();
        assert_eq!(g.architecture(), Some("bailingmoe3_loop"));
        assert_eq!(g.block_count(), Some(20));
        assert_eq!(g.embedding_length(), Some(2048));
        assert_eq!(
            g.get_i32_array("dflash.target_layer_ids"),
            Some(vec![4, 8, 12, 16, 22])
        );
        let norm_bytes = g.tensor_bytes("norm.weight").unwrap();
        assert_eq!(norm_bytes.len(), 16);
        let floats: Vec<f32> = norm_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(floats, vec![1.0, 2.0, 3.0, 4.0]);

        let proj_bytes = g.tensor_bytes("proj.weight").unwrap();
        assert_eq!(proj_bytes.len(), 8);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_duplicate_tensor_names() {
        let dir = std::env::temp_dir().join(format!("strata_gguf_dup_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("dup.gguf");

        let mut w = GgufWriter::new("test");
        w.add_tensor_f32("dup.weight", vec![2], &[1.0, 2.0]);
        w.add_tensor_f32("dup.weight", vec![2], &[3.0, 4.0]);
        w.write_to_file(&p).unwrap();

        let err = GgufFile::open(&p).unwrap_err();
        assert!(matches!(err, GgufError::DuplicateTensor(n) if n == "dup.weight"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sharded_gguf_splices_two_shards() {
        let dir = std::env::temp_dir().join(format!("strata_gguf_sh_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = dir.join("m-00001-of-00002.gguf");
        let p2 = dir.join("m-00002-of-00002.gguf");

        let mut w1 = GgufWriter::new("qwen4exp");
        w1.add_u32("split.no", 0);
        w1.add_u32("split.count", 2);
        w1.add_tensor_f32("t1", vec![2], &[1.0, 2.0]);
        w1.write_to_file(&p1).unwrap();

        let mut w2 = GgufWriter::new("qwen4exp");
        w2.add_u32("split.no", 1);
        w2.add_u32("split.count", 2);
        w2.add_tensor_f32("t2", vec![2], &[3.0, 4.0]);
        w2.write_to_file(&p2).unwrap();

        let s = ShardedGguf::open(&p1).unwrap();
        assert_eq!(s.shards.len(), 2);
        assert_eq!(s.all_tensors().len(), 2);
        assert!(s.tensor_bytes("t1").is_ok());
        assert!(s.tensor_bytes("t2").is_ok());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn q2_0_and_strata_block_geometry() {
        assert_eq!(GgmlType::Q2_0.block_geometry(), (64, 18));
        assert_eq!(GgmlType::NVFP4.block_geometry(), (64, 36));
        assert_eq!(GgmlType::MXFP4.block_geometry(), (32, 17));
        assert_eq!(GgmlType::IQ4NL.block_geometry(), (32, 18));
        assert_eq!(GgmlType::Q2_0.tensor_bytes(&[128, 4]), 144);
    }

    #[test]
    fn reads_llama_cpp_vocab_fixtures() {
        let models = repo_root().join("third_party/llama.cpp/models");
        for name in [
            "ggml-vocab-qwen35.gguf",
            "ggml-vocab-gemma-4.gguf",
            "ggml-vocab-deepseek-llm.gguf",
        ] {
            let p = models.join(name);
            if !p.exists() {
                continue;
            }
            let g = GgufFile::open(&p).unwrap();
            let toks = g.get_string_array("tokenizer.ggml.tokens").unwrap();
            assert!(!toks.is_empty(), "{name} should have tokens");
        }
    }
}
