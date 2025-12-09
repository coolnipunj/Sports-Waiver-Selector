#!/bin/bash
# Setup script for Sports Waiver-Wire Recommender

set -e

echo "🏈 Sports Waiver-Wire Recommender - Setup Script"
echo "================================================"

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "📦 Installing uv package manager..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$PATH"
fi

# Create virtual environment
echo "🐍 Creating Python virtual environment..."
uv venv
source .venv/bin/activate

# Install Python dependencies
echo "📚 Installing Python dependencies..."
uv pip install -e ".[dev]"

# Set up pre-commit hooks
echo "🔧 Setting up pre-commit hooks..."
pre-commit install

# Create necessary directories
echo "📁 Creating data directories..."
mkdir -p data/raw
mkdir -p data/features
mkdir -p data/ge
mkdir -p logs

# Copy environment file
if [ ! -f .env ]; then
    echo "⚙️  Creating .env file..."
    cp .env.example .env
    echo "✏️  Please edit .env with your configuration"
fi

# Initialize database
echo "🗄️  Initializing database..."
python -c "from services.api.database import init_db; init_db()"

# Frontend setup
echo "🎨 Setting up frontend..."
cd web
if command -v npm &> /dev/null; then
    npm install
    echo "✅ Frontend dependencies installed"
else
    echo "⚠️  npm not found. Skipping frontend setup."
    echo "   Install Node.js and run: cd web && npm install"
fi
cd ..

echo ""
echo "✅ Setup complete!"
echo ""
echo "📋 Next steps:"
echo "1. Edit .env with your configuration"
echo "2. Start services:"
echo "   - Backend:  uvicorn services.api.main:app --reload"
echo "   - Frontend: cd web && npm run dev"
echo "   - MLflow:   mlflow server --host 0.0.0.0 --port 5000"
echo "   - Redis:    redis-server"
echo ""
echo "3. Or use Docker Compose:"
echo "   docker-compose up -d"
echo ""
echo "4. Ingest data:"
echo "   python -m pipelines.etl.ingest --seasons 2024"
echo ""
echo "5. Train model:"
echo "   python -m pipelines.train.train --model lightgbm --optimize"
echo ""
echo "Happy coding! 🚀"
