use faiss::{Index, IndexFactory, MetricType, IndexType};
use std::collections::HashMap;

pub struct ItemIndex {
    index: faiss::IndexImpl,
    id_map: HashMap<i64, i32>,  // faiss_id → наш item_id
    dim: usize,
}

impl ItemIndex {
    pub fn new(dim: usize) -> anyhow::Result<Self> {
        // Создаём HNSW (самый быстрый для <1M товаров) или IVF для миллионов
        let index = IndexFactory::new(dim as i32, "HNSW32", MetricType::InnerProduct)?;
        Ok(Self {
            index,
            id_map: HashMap::new(),
            dim,
        })
    }

    pub fn add_items(&mut self, item_ids: &[i32], embeddings: &[Vec<f32>]) -> anyhow::Result<()> {
        assert_eq!(item_ids.len(), embeddings.len());
        let mut flat_emb = Vec::with_capacity(item_ids.len() * self.dim);
        for emb in embeddings {
            flat_emb.extend_from_slice(emb);
        }
        self.index.add(flat_emb.as_slice())?;
        
        for (i, &id) in item_ids.iter().enumerate() {
            self.id_map.insert(i as i64, id);
        }
        Ok(())
    }

    pub fn search(&self, query_emb: &[f32], k: usize) -> anyhow::Result<Vec<i32>> {
        let (dists, labels) = self.index.search(query_emb, k as i32)?;
        Ok(labels.iter()
            .filter_map(|&label| self.id_map.get(&label).copied())
            .collect())
    }
}