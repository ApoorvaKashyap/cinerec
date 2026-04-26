# CineRec - A Movie Recommendation System

A next-generation movie recommendation system powered by advanced Machine Learning techniques, combining collaborative filtering, content-based filtering, and intelligent questionnaire-driven cold-start handling.

## Overview

CineRec addresses the challenge of choice overload in streaming platforms by delivering hyper-personalized movie recommendations. The system uses a hybrid approach that combines user interaction patterns with semantic content analysis to provide accurate suggestions, even for new users with limited viewing history.

## Features

- **Hybrid Recommendation Engine**: Combines collaborative filtering (SVD-based matrix factorization) with content-based filtering (Sentence Transformer embeddings) for accurate recommendations
- **Cold-Start Solution**: Intelligent onboarding questionnaire captures user preferences for new users without viewing history
- **Secure Authentication**: JWT-based stateless authentication with Argon2 password hashing and token refresh mechanisms
- **User Profile Management**: Comprehensive user settings, watch history tracking, and preference management
- **Movie Database**: Rich metadata including plots, genres, cast, streaming platform availability, and posters
- **Responsive UI**: Modern interface built with SvelteKit and TailwindCSS supporting both light and dark themes

## Technology Stack

### Frontend

- **SvelteKit**: Modern reactive framework for building fast web applications
- **TailwindCSS**: Utility-first CSS framework for responsive design
- **Vite**: Fast build tool and bundler

### Backend

- **FastAPI**: High-performance Python web framework for RESTful APIs
- **Uvicorn**: ASGI server for development
- **Gunicorn**: Production-grade application server

### Database

- **PostgreSQL**: Relational database with ACID compliance (v15.0+)
- **psycopg2/asyncpg**: Database drivers for Python

### Machine Learning

- **scikit-learn**: SVD implementation for collaborative filtering
- **scikit-surprise**: Specialized recommender system algorithms
- **sentence-transformers**: Semantic embeddings for content-based filtering
- **pandas & NumPy**: Data processing and numerical computations

### Security

- **PyJWT**: JSON Web Token implementation
- **Argon2**: Strong password hashing with memory-hard algorithm

## System Architecture

The system follows a three-tier architecture:

1. **Presentation Layer**: SvelteKit frontend with responsive design
2. **Application Layer**: FastAPI backend exposing API endpoints
3. **Data Layer**: PostgreSQL database with normalized schema

## Core Modules

### Authentication Module

Handles user registration, login, logout, and JWT token management with Argon2 password hashing.

### Recommendation Engine Module

- **Collaborative Filtering**: SVD-based matrix factorization on user-item rating matrices
- **Content-Based Filtering**: Sentence Transformer embeddings with cosine similarity for semantic matching
- **Hybrid Scoring**: Weighted combination of both approaches with configurable parameters

### Questionnaire Module

Interactive onboarding system capturing user preferences for genres, mood, content maturity, and duration to handle cold-start scenarios.

### Movie Management Module

Stores and retrieves movie metadata with support for searching, filtering by genre/year/rating, and browsing with pagination.

### Data Ingestion Module

Loads MovieLens datasets and enriches metadata using OMDB/TMDB APIs for posters, plots, and streaming platform links.

## Documentation

The backend API and internal modules are fully documented using Sphinx.

To build and view the documentation locally:

1. Ensure you have the development dependencies installed:
   ```bash
   uv sync
   ```
2. Navigate to the `docs/` directory and build the HTML files:
   ```bash
   cd docs
   make html
   ```
3. Open `docs/build/html/index.html` in your web browser to view the interactive documentation.

## Testing

The project includes a pytest test suite covering authentication, Pydantic schema validation, ML ranking/re-ranking logic, evaluation metrics, and utility functions — all without requiring a database or GPU.

### Running the Tests

```bash
uv run pytest tests/ -v
```

### Test Coverage

| Module | Tests |
|---|---|
| `src/app/auth.py` | Password hashing, JWT creation & decoding, expiry and invalid-key handling |
| `src/app/schemas.py` | Request/response validation, field constraints, enum completeness |
| `src/utils/time.py` | UTC/local time generation, ISO formatting |
| `src/ml/pipeline/text.py` | Profile text construction, keyword deduplication |
| `src/ml/engine/rank.py` | Dual-band ranking formula, sort order, row count |
| `src/ml/engine/mmr.py` | MMR diversity, uniqueness, edge cases (zero vector, k > pool) |
| `src/ml/evaluation/metrics.py` | NDCG correctness, embedding averaging, unknown-ID handling |

## License

This project was developed as part of the MCA program at IGNOU (MCSP-232). For academic integrity, please reference appropriately if using any components.

## Acknowledgments

- MovieLens for dataset provision
- OMDB and TMDB for movie metadata APIs
