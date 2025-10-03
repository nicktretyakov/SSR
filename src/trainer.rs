use crate::model::RecommendationModel;

#[derive(Debug)]
pub struct ModelTrainer {
    learning_rate: f32,
    loss_history: Vec<f32>,
}

impl ModelTrainer {
    pub fn new(learning_rate: f32) -> Self {
        Self {
            learning_rate,
            loss_history: Vec::new(),
        }
    }

    pub fn train_step(
        &mut self,
        model: &RecommendationModel,
        inputs: &[f32],
        targets: &[f32],
    ) -> f32 {
        // Simplified training step - in production, use proper backpropagation
        let predictions = model.forward(inputs);

        // Calculate MSE loss
        let loss: f32 = predictions
            .iter()
            .zip(targets.iter())
            .map(|(p, t)| (p - t).powi(2))
            .sum::<f32>()
            / predictions.len() as f32;

        self.loss_history.push(loss);

        // Keep only last 100 losses
        if self.loss_history.len() > 100 {
            self.loss_history.remove(0);
        }

        loss
    }

    pub fn get_loss_history(&self) -> &[f32] {
        &self.loss_history
    }

    pub fn get_avg_loss(&self) -> f32 {
        if self.loss_history.is_empty() {
            return 0.0;
        }
        self.loss_history.iter().sum::<f32>() / self.loss_history.len() as f32
    }
}
