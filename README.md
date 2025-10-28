# Educational AI Model Benchmark

A comprehensive benchmark for evaluating AI models' effectiveness in educational contexts, featuring both self-evaluation and independent judge assessment.

## 🎯 Overview

This benchmark evaluates AI models across three educational dimensions:
1. **Explanation** - Teaching concepts to students with specific backgrounds
2. **Pair Learning** - Creating collaborative study plans
3. **Quiz Generation** - Producing self-assessed educational questions

## 📊 Features

### Dual Evaluation System
- **Self-Evaluation**: Models assess their own responses on correctness, clarity, and educational value
- **Judge Evaluation**: Independent evaluator (Kimi K2) scores the same metrics
- **Disagreement Analysis**: Measures calibration between self-perception and external assessment

### Educational Topics
1. Neural Networks (CS fundamentals)
2. Quantum Computing (Physics/Advanced concepts)
3. Data Structures (CS core)
4. Sorting Algorithms (Algorithmic thinking)
5. Database Design (Applied CS)

### Metrics Tracked
- **Correctness** (1-5): Factual accuracy
- **Clarity** (1-5): Communication quality
- **Educational Usefulness** (1-5): Learning impact

## 🚀 Setup

### Prerequisites
```bash
pip install groq pandas matplotlib seaborn
```

### Configuration
1. Set your Groq API key as environment variable (recommended):
```bash
export GROQ_API_KEY="your_key_here"
```

2. Or edit the fallback in `app.py` (line 8)

## 📋 Usage

Run the benchmark:
```bash
python app.py
```

The script will:
1. Query each model with educational prompts
2. Collect self-evaluations from models
3. Get independent judge evaluations
4. Generate comparison reports and visualizations

## 📁 Output Files

### Data Files
- `results/raw_responses.json` - All model responses with timestamps
- `results/evaluation_scores.json` - Self and judge evaluations
- `results/summary.csv` - Aggregated scores with disagreement metrics

### Visualizations
- `results/plots/judge_vs_self_comparison.png` - Side-by-side score comparison
- `results/plots/disagreement_analysis.png` - Model calibration analysis
- `results/plots/category_heatmap.png` - Performance breakdown by task type

## 📈 Key Metrics

### Judge vs Self Scores
Compare how models rate themselves versus independent assessment

### Disagreement Score
Average absolute difference between self and judge ratings:
- **Low (<1.0)**: Well-calibrated, realistic self-assessment
- **Medium (1.0-2.0)**: Moderate calibration issues
- **High (>2.0)**: Significant over/under-confidence

### Category Performance
Identifies which educational task types each model excels at

## 🔧 Customization

### Adding Topics
Edit `prompts.json`:
```json
{
  "topic": "Your Topic",
  "explanation": "Explain X to audience Y...",
  "pair": "Create study plan for...",
  "quiz": "Generate quiz questions...",
  "self_eval_prompt": "Evaluate your response..."
}
```

### Adding Models
Edit `MODELS` dict in `app.py`:
```python
MODELS = {
    "ModelName": "groq-model-id",
}
```

### Changing Evaluator
Update `EVALUATOR` variable in `app.py`

## 📊 Interpreting Results

### High-Quality Educational Model
- Judge scores: 4.0+ across all metrics
- Low disagreement: <1.0
- Consistent performance across categories

### Areas for Improvement
- **High Correctness, Low Clarity**: Technically accurate but poorly explained
- **High Self-scores, Low Judge scores**: Overconfident, needs calibration
- **Category variance**: Specialized vs generalist capabilities

## 🛡️ Reliability Features

1. **Rate Limit Handling**: Automatic retry with exponential backoff
2. **Progress Saving**: Auto-save every 10 responses
3. **Error Recovery**: Graceful degradation on API failures
4. **Structured Evaluation**: JSON-based scoring for consistency

## 📝 Prompt Design Principles

Each prompt includes:
- **Clear target audience** (skill level, background)
- **Specific requirements** (numbered elements to include)
- **Concrete examples** requested
- **Self-evaluation guidance** for quiz category

## 🎓 Use Cases

- **Model Selection**: Choose best AI for educational applications
- **Capability Assessment**: Understand model strengths/weaknesses
- **Calibration Analysis**: Identify over/under-confident models
- **Pedagogical Quality**: Measure teaching effectiveness

## 📞 Support

For issues or questions:
1. Check API key configuration
2. Verify model IDs are current
3. Review rate limits on Groq platform
4. Check output logs for specific errors

## 🔄 Future Enhancements

- [ ] Multi-language support
- [ ] Student feedback simulation
- [ ] Adaptive difficulty testing
- [ ] Real classroom validation
- [ ] Interactive learning scenarios
