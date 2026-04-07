use actix_web::{web, App, HttpServer, HttpResponse, Error, middleware::Logger};
use actix_cors::Cors;
use serde::{Serialize, Deserialize};
use std::sync::{Arc, RwLock, Mutex as StdMutex};
use moka::future::Cache;
use tokio::sync::Mutex;
use rand::Rng;
use std::collections::HashMap;
use std::time::{Duration, Instant};
use env_logger::Env;
use log::info;
use anyhow::Result as AnyhowResult;
use std::fs;

// === ИМПОРТЫ ort ===
use ort::{
    session::{Session, builder::GraphOptimizationLevel},
    value::Value,
    inputs,
};
use ndarray::Array2;

// ====================== EMBEDDING (без Faiss) ======================
mod embedding {
    use super::*;

    #[derive(Clone)]
    pub struct TwoTower {
        pub user_session: Arc<StdMutex<Session>>,
    }

    impl TwoTower {
        pub fn load(user_onnx_path: &str) -> AnyhowResult<Self> {
            let model_bytes = fs::read(user_onnx_path)?;

            let session = Session::builder()?
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .with_intra_threads(6)?
                .commit_from_memory(&model_bytes)?;

            Ok(Self {
                user_session: Arc::new(StdMutex::new(session)),
            })
        }

        pub fn get_user_embedding(&self, user_features: &[f32]) -> AnyhowResult<Vec<f32>> {
            let input_array = Array2::from_shape_vec((1, user_features.len()), user_features.to_vec())?;
            let shape = input_array.shape().to_vec();
            let data = input_array.into_raw_vec();
            let input_value = Value::from_array((shape, data))?;

            let mut guard = self.user_session.lock().unwrap();
            let outputs = guard.run(inputs!["input" => input_value])?;

            let (_, data) = outputs[0].try_extract_tensor::<f32>()?;
            Ok(data.to_vec())
        }
    }

    // Простой индекс без Faiss
    pub struct ItemIndex {
        embeddings: Vec<Vec<f32>>,
        item_ids: Vec<i32>,
    }

    impl ItemIndex {
        pub fn new() -> Self {
            Self {
                embeddings: Vec::new(),
                item_ids: Vec::new(),
            }
        }

        pub fn add_items(&mut self, item_ids: &[i32], embeddings: &[Vec<f32>]) {
            self.item_ids.extend_from_slice(item_ids);
            self.embeddings.extend_from_slice(embeddings);
        }

        pub fn search(&self, query_emb: &[f32], k: usize) -> Vec<i32> {
            let mut scores: Vec<(f32, i32)> = self.embeddings
                .iter()
                .zip(&self.item_ids)
                .map(|(emb, &id)| {
                    let dot: f32 = emb.iter().zip(query_emb).map(|(a, b)| a * b).sum();
                    (dot, id)
                })
                .collect();

            scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            scores.into_iter().take(k).map(|(_, id)| id).collect()
        }
    }
}

use embedding::{TwoTower, ItemIndex};

// ====================== APP STATE ======================
struct AppState {
    towers: Arc<TwoTower>,
    item_index: Arc<RwLock<ItemIndex>>,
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
    message: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct TrainResponse {
    success: bool,
    message: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct MetricsResponse {
    metrics: Metrics,
    cache_size: u64,
    model_last_updated: String,
}

// ====================== HELPERS ======================
fn prepare_user_features(user_id: i32) -> Vec<f32> {
    let mut rng = rand::thread_rng();
    let mut features: Vec<f32> = (0..64)
        .map(|i| (user_id as f32 * 0.1 + i as f32 * 0.05) % 1.0)
        .collect();

    let mean: f32 = features.iter().sum::<f32>() / features.len() as f32;
    let std: f32 = (features.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / features.len() as f32)
        .sqrt()
        .max(1e-5);
    features = features.into_iter().map(|x| (x - mean) / std).collect();

    for f in features.iter_mut() {
        *f += rng.gen_range(-0.02..0.02);
    }
    features
}

fn fetch_items(item_ids: Vec<i32>) -> Vec<Item> {
    item_ids
        .into_iter()
        .enumerate()
        .map(|(idx, id)| Item {
            id,
            name: format!("Product {}", id),
            description: "High-quality product with excellent features".to_string(),
            category: ["Electronics", "Books", "Clothing", "Home", "Sports"][idx % 5].to_string(),
            rating: 4.0 + (idx as f32 * 0.2) % 1.0,
            image_url: Some(format!("https://picsum.photos/seed/{}/400/300", id)),
        })
        .collect()
}

// ====================== HANDLERS ======================
async fn recommendations_handler(
    data: web::Data<Arc<AppState>>,
    query: web::Query<HashMap<String, String>>,
) -> Result<HttpResponse, Error> {
    let start = Instant::now();
    let user_id: i32 = query.get("user_id").and_then(|s| s.parse().ok()).unwrap_or(1);
    let k = query.get("k").and_then(|s| s.parse().ok()).unwrap_or(10);

    let mut cached = false;
    let recommendations = if let Some(recos) = data.cache.get(&user_id).await {
        info!("Cache hit for user_id: {}", user_id);
        cached = true;
        let mut metrics = data.metrics.write().unwrap();
        metrics.cache_hits += 1;
        recos
    } else {
        info!("Cache miss for user_id: {}", user_id);
        let mut metrics = data.metrics.write().unwrap();
        metrics.cache_misses += 1;
        drop(metrics);

        let user_features = prepare_user_features(user_id);
        let user_emb = {
            let towers = data.towers.clone();
            tokio::task::spawn_blocking(move || towers.get_user_embedding(&user_features))
                .await
                .map_err(|e| actix_web::error::ErrorInternalServerError(format!("{:?}", e)))?
                .map_err(|e| actix_web::error::ErrorInternalServerError(format!("{:?}", e)))?
        };

        let recos = {
            let index = data.item_index.read().unwrap();
            index.search(&user_emb, k)
        };

        data.cache.insert(user_id, recos.clone()).await;
        recos
    };

    let items = fetch_items(recommendations);
    let duration = start.elapsed().as_secs_f64() * 1000.0;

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

async fn train_handler(
    data: web::Data<Arc<AppState>>,
    _req: web::Json<TrainRequest>,
) -> Result<HttpResponse, Error> {
    info!("Train request received (real training is done offline in Python)");
    let mut last_update = data.last_update.lock().await;
    *last_update = Instant::now();
    Ok(HttpResponse::Ok().json(TrainResponse {
        success: true,
        message: "Models reloaded (dummy). Real training happens in Python.".to_string(),
    }))
}

async fn metrics_handler(data: web::Data<Arc<AppState>>) -> Result<HttpResponse, Error> {
    let metrics = data.metrics.read().unwrap().clone();
    let cache_size = data.cache.entry_count();
    let last_update = data.last_update.lock().await;
    let elapsed = last_update.elapsed().as_secs();

    Ok(HttpResponse::Ok().json(MetricsResponse {
        metrics,
        cache_size,
        model_last_updated: format!("{} seconds ago", elapsed),
    }))
}

async fn health_handler() -> Result<HttpResponse, Error> {
    Ok(HttpResponse::Ok().json(serde_json::json!({
        "status": "healthy",
        "timestamp": chrono::Utc::now().to_rfc3339(),
        "model": "Two-Tower + ONNX"
    })))
}

// ====================== MAIN ======================
#[actix_web::main]
async fn main() -> std::io::Result<()> {
    env_logger::Builder::from_env(Env::default().default_filter_or("info")).init();
    dotenv::dotenv().ok();

    info!("🚀 Starting REAL Two-Tower Recommendation Backend...");

    let towers = Arc::new(
        TwoTower::load("models/user_tower.onnx")
            .expect("❌ Failed to load User Tower ONNX. Run create_user_tower.py first!"),
    );

    let mut item_index = ItemIndex::new();
    let item_ids: Vec<i32> = (1..=500).collect();
    let dummy_embeddings: Vec<Vec<f32>> = (0..500)
        .map(|_| {
            let mut rng = rand::thread_rng();
            (0..64).map(|_| rng.gen_range(-1.0..1.0)).collect()
        })
        .collect();

    item_index.add_items(&item_ids, &dummy_embeddings);

    let item_index = Arc::new(RwLock::new(item_index));

    let cache = Cache::builder()
        .time_to_live(Duration::from_secs(300))
        .max_capacity(5000)
        .build();

    let metrics = Arc::new(RwLock::new(Metrics::default()));
    let last_update = Arc::new(Mutex::new(Instant::now()));

    let app_state = Arc::new(AppState {
        towers,
        item_index,
        cache,
        metrics,
        last_update,
    });

    info!("✅ Two-Tower ready. Server starting on 127.0.0.1:8080");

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