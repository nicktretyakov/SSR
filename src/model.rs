use rand::Rng;

#[derive(Debug)]
pub struct RecommendationModel {
    weights: Vec<Vec<f32>>,
    input_size: usize,
    output_size: usize,
}

impl RecommendationModel {
    pub fn new(input_size: usize, output_size: usize) -> Self {
        let mut rng = rand::thread_rng();
        
        // Initialize weights with Xavier initialization
        let scale = (2.0 / (input_size + output_size) as f32).sqrt();
        let weights = (0..output_size)
            .map(|_| {
                (0..input_size)
                    .map(|_| rng.gen_range(-scale..scale))
                    .collect()
            })
            .collect();
        
        Self {
            weights,
            input_size,
            output_size,
        }
    }
    
    pub fn forward(&self, xs: &[f32]) -> Vec<f32> {
        assert_eq!(xs.len(), self.input_size, "Input size mismatch");
        
        let mut out = vec![0.0; self.output_size];
        
        for (i, row) in self.weights.iter().enumerate() {
            let mut sum = 0.0;
            for (w, x) in row.iter().zip(xs.iter()) {
                sum += w * x;
            }
            // Apply tanh activation
            out[i] = sum.tanh();
        }
        
        out
    }
    
    pub fn get_weights(&self) -> &Vec<Vec<f32>> {
        &self.weights
    }
    
    pub fn update_weights(&mut self, new_weights: Vec<Vec<f32>>) {
        assert_eq!(new_weights.len(), self.output_size);
        assert_eq!(new_weights[0].len(), self.input_size);
        self.weights = new_weights;
    }
}
