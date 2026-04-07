use ort::{Session, SessionBuilder, Value, EnvBuilder};
use ndarray::{Array2, Axis};
use std::sync::Arc;

#[derive(Clone)]
pub struct TwoTower {
    user_session: Arc<Session>,   // User Tower (input: user features)
    item_session: Arc<Session>,   // Item Tower (input: item features) — используется только оффлайн
}

impl TwoTower {
    pub fn load(user_onnx: &str, item_onnx: &str) -> anyhow::Result<Self> {
        let env = EnvBuilder::new().build()?;
        
        let user_session = SessionBuilder::new(&env)?
            .with_optimization_level(ort::GraphOptimizationLevel::Level3)?
            .with_intra_threads(4)?
            .commit_from_file(user_onnx)?;

        let item_session = SessionBuilder::new(&env)?
            .with_optimization_level(ort::GraphOptimizationLevel::Level3)?
            .commit_from_file(item_onnx)?;

        Ok(Self {
            user_session: Arc::new(user_session),
            item_session: Arc::new(item_session),
        })
    }

    // Вычисляем эмбеддинг пользователя на лету (10–512 размер)
    pub fn get_user_embedding(&self, user_features: &[f32]) -> anyhow::Result<Vec<f32>> {
        let input_array = Array2::from_shape_vec((1, user_features.len()), user_features.to_vec())?;
        let input_value = Value::from_array(input_array)?;

        let outputs = self.user_session.run(&[("input".into(), input_value)], &["embedding".into()])?;
        let emb = outputs[0].try_extract_tensor::<f32>()?;
        
        Ok(emb.to_owned().into_raw_vec())  // возвращаем 1D вектор
    }
}