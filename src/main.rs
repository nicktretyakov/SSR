use actix_web::{web, App, HttpServer, HttpResponse, Error, middleware::Logger};
use actix_cors::Cors;
use serde::{Serialize, Deserialize};
use std::sync::{Arc, RwLock};
use moka::future::Cache;
use tokio::sync::Mutex;
use rand::Rng;
use std::collections::HashMap;
use std::time::{Duration, Instant};
use env_logger::Env;
use log::info;

mod model;
mod trainer;

use model::RecommendationModel;
use trainer::ModelTrainer;

// Application state
struct AppState {
    model: Arc<RwLock<RecommendationModel>>,
    trainer: Arc<Mutex<ModelTrainer>>,
    cache: Cache<i32, Vec<i32>>,
    metrics: Arc<RwLock<Metrics>>,
    last_update: Arc<Mutex<Instant>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Metrics {
    total_requests: u64,
    cache_hits: u64,
    cache_misses: u64,
    avg_response_time: f64,
    last_request_time: f64,
}

impl Default for Metrics {
    fn default() -> Self {
        Self {
            total_requests: 0,
            cache_hits: 0,
            cache_misses: 0,
            avg_response_time: 0.0,
            last_request_time: 0.0,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct RecommendationRequest {
    user_id: i32,
    k: Option<usize>,
    threshold: Option<f32>,
}

#[derive(Debug, Serialize, Deserialize)]
struct RecommendationResponse {
    user_id: i32,
    recommendations: Vec<Item>,
    cached: bool,
    response_time_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Item {
    id: i32,
    name: String,
    description: String,
    category: String,
    rating: f32,
    image_url: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct TrainRequest {
    batch_size: usize,
    epochs: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct TrainResponse {
    success: bool,
    final_loss: f32,
    epochs_completed: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct MetricsResponse {
    metrics: Metrics,
    cache_size: u64,
    model_last_updated: String,
}

// Prepare input features with normalization
fn prepare_input(user_id: i32) -> Vec<f32> {
    // Generate dummy features based on user_id
    let mut rng = rand::thread_rng();
    let mut features: Vec<f32> = (0..10)
        .map(|i| (user_id as f32 * 0.1 + i as f32 * 0.05) % 1.0)
        .collect();
    
    // Normalize features
    let mean: f32 = features.iter().sum::<f32>() / features.len() as f32;
    let std: f32 = (features.iter()
        .map(|x| (x - mean).powi(2))
        .sum::<f32>() / features.len() as f32)
        .sqrt();
    
    features = features.into_iter()
        .map(|x| (x - mean) / std.max(1e-5))
        .collect();
    
    // Add noise for augmentation
    for f in features.iter_mut() {
        *f += rng.gen_range(-0.01..0.01);
    }
    
    features
}

// Process model output with top-k selection
fn process_output(scores: Vec<f32>, k: usize, threshold: f32) -> Vec<i32> {
    let mut indexed_scores: Vec<(usize, f32)> = scores
        .into_iter()
        .enumerate()
        .filter(|(_, s)| *s > threshold)
        .collect();
    
    indexed_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    indexed_scores
        .into_iter()
        .take(k)
        .map(|(idx, _)| idx as i32)
        .collect()
}

// Fetch items based on IDs
fn fetch_items(item_ids: Vec<i32>) -> Vec<Item> {
    item_ids
        .into_iter()
        .enumerate()
        .map(|(idx, id)| Item {
            id,
            name: format!("Product {}", id),
            description: format!("High-quality product with excellent features"),
            category: ["Electronics", "Books", "Clothing", "Home", "Sports"][idx % 5].to_string(),
            rating: 3.5 + (idx as f32 * 0.3) % 1.5,
            image_url: Some(format!("https://picsum.photos/seed/{}/400/300", id)),
        })
        .collect()
}

// Recommendations handler
async fn recommendations_handler(
    data: web::Data<Arc<AppState>>,
    query: web::Query<HashMap<String, String>>,
) -> Result<HttpResponse, Error> {
    let start = Instant::now();
    
    let user_id: i32 = query
        .get("user_id")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    
    let k = query
        .get("k")
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    
    let threshold = query
        .get("threshold")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.3);
    
    let mut cached = false;
    
    // Check cache
    let recommendations = if let Some(recos) = data.cache.get(&user_id).await {
        info!("Cache hit for user_id: {}", user_id);
        cached = true;
        
        // Update metrics
        let mut metrics = data.metrics.write().unwrap();
        metrics.cache_hits += 1;
        
        recos
    } else {
        info!("Cache miss for user_id: {}", user_id);
        
        // Update metrics
        let mut metrics = data.metrics.write().unwrap();
        metrics.cache_misses += 1;
        drop(metrics);
        
        // Prepare input
        let input = prepare_input(user_id);
        
        // Get prediction from model
        let scores = {
            let model = data.model.read().unwrap();
            model.forward(&input)
        };
        
        let recos = process_output(scores, k, threshold);
        data.cache.insert(user_id, recos.clone()).await;
        recos
    };
    
    let items = fetch_items(recommendations);
    
    let duration = start.elapsed().as_secs_f64() * 1000.0;
    
    // Update metrics
    let mut metrics = data.metrics.write().unwrap();
    metrics.total_requests += 1;
    metrics.last_request_time = duration;
    metrics.avg_response_time = (metrics.avg_response_time * (metrics.total_requests - 1) as f64 + duration) 
        / metrics.total_requests as f64;
    
    let response = RecommendationResponse {
        user_id,
        recommendations: items,
        cached,
        response_time_ms: duration,
    };
    
    Ok(HttpResponse::Ok().json(response))
}

// Train handler
async fn train_handler(
    data: web::Data<Arc<AppState>>,
    req: web::Json<TrainRequest>,
) -> Result<HttpResponse, Error> {
    info!("Starting training with {} epochs", req.epochs);
    
    let mut trainer = data.trainer.lock().await;
    let model = data.model.read().unwrap();
    
    let mut final_loss = 0.0;
    
    for epoch in 0..req.epochs {
        // Generate random training data
        let mut rng = rand::thread_rng();
        let inputs: Vec<f32> = (0..req.batch_size * 10)
            .map(|_| rng.gen_range(0.0..1.0))
            .collect();
        let targets: Vec<f32> = (0..req.batch_size * 100)
            .map(|_| rng.gen_range(0.0..1.0))
            .collect();
        
        final_loss = trainer.train_step(&model, &inputs, &targets);
        
        if epoch % 10 == 0 {
            info!("Epoch {}: loss = {}", epoch, final_loss);
        }
    }
    
    // Update last_update timestamp
    let mut last_update = data.last_update.lock().await;
    *last_update = Instant::now();
    
    let response = TrainResponse {
        success: true,
        final_loss,
        epochs_completed: req.epochs,
    };
    
    Ok(HttpResponse::Ok().json(response))
}

// Metrics handler
async fn metrics_handler(
    data: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, Error> {
    let metrics = data.metrics.read().unwrap().clone();
    let cache_size = data.cache.entry_count();
    let last_update = data.last_update.lock().await;
    let elapsed = last_update.elapsed().as_secs();
    
    let response = MetricsResponse {
        metrics,
        cache_size,
        model_last_updated: format!("{} seconds ago", elapsed),
    };
    
    Ok(HttpResponse::Ok().json(response))
}

// Health check handler
async fn health_handler() -> Result<HttpResponse, Error> {
    Ok(HttpResponse::Ok().json(serde_json::json!({
        "status": "healthy",
        "timestamp": chrono::Utc::now().to_rfc3339(),
    })))
}

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    // Initialize logging
    env_logger::Builder::from_env(Env::default().default_filter_or("info")).init();
    
    // Load environment variables
    dotenv::dotenv().ok();
    
    info!("Initializing ML Recommendation Backend...");
    
    // Initialize model
    let model = RecommendationModel::new(10, 100);
    let model_arc = Arc::new(RwLock::new(model));
    
    // Initialize trainer
    let trainer = ModelTrainer::new(0.001);
    let trainer_arc = Arc::new(Mutex::new(trainer));
    
    // Initialize cache with TTL
    let cache = Cache::builder()
        .time_to_live(Duration::from_secs(300))
        .max_capacity(1000)
        .build();
    
    // Initialize metrics
    let metrics = Arc::new(RwLock::new(Metrics::default()));
    let last_update = Arc::new(Mutex::new(Instant::now()));
    
    // Create application state
    let app_state = Arc::new(AppState {
        model: model_arc,
        trainer: trainer_arc,
        cache,
        metrics,
        last_update,
    });
    
    info!("Starting HTTP server on 127.0.0.1:8080");
    
    // Start HTTP server
    HttpServer::new(move || {
        let cors = Cors::default()
            .allow_any_origin()
            .allow_any_method()
            .allow_any_header()
            .max_age(3600);
        
        App::new()
            .app_data(web::Data::new(app_state.clone()))
            .wrap(Logger::default())
            .wrap(cors)
            .route("/health", web::get().to(health_handler))
            .route("/api/recommendations", web::get().to(recommendations_handler))
            .route("/api/ml/train", web::post().to(train_handler))
            .route("/api/ml/metrics", web::get().to(metrics_handler))
    })
    .workers(4)
    .bind("127.0.0.1:8080")?
    .run()
    .await
}
