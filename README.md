# 🔍 System Prompts Leak Toolkit
*Extract, analyze, and leverage system prompts from popular AI chatbots*

<div align="center">

[![Join The Agentic Advantage](https://img.shields.io/badge/JOIN-The_Agentic_Advantage-blue?style=for-the-badge)](https://www.skool.com/ai-elite-9507/about?ref=67521860944147018da6145e3db6e51c)

*Want to build real projects? Join builders who ship.*

</div>

---

A production-ready toolkit for extracting and analyzing system prompts from ChatGPT, Claude, Gemini, and other AI models. Based on the trending [system_prompts_leaks](https://github.com/asgeirtj/system_prompts_leaks) repository, but with actual working code you can run today.

## 🚀 Quick Start

```bash
# 1. Clone and enter directory
git clone https://github.com/yourusername/system-prompts-leak-toolkit.git
cd system-prompts-leak-toolkit

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run basic extraction
python examples/basic_usage.py
```

## 💡 What You Get

- **Curated System Prompts**: Pre-extracted prompts from ChatGPT, Claude, Gemini
- **Extraction Tools**: Methods to leak prompts from new models
- **Analysis Framework**: Compare and analyze prompt patterns
- **Template Library**: Ready-to-use prompt templates for your projects

## 📋 Code Examples

### Basic Prompt Extraction

```python
from src.prompts import SystemPromptExtractor

# Extract ChatGPT system prompt
extractor = SystemPromptExtractor()
chatgpt_prompt = extractor.get_prompt('chatgpt-4')
print(chatgpt_prompt)

# Get all available prompts
all_prompts = extractor.list_available()
for model, prompt in all_prompts.items():
    print(f"{model}: {prompt[:100]}...")
```

### Advanced Prompt Analysis

```python
from src.utils import PromptAnalyzer
from src.templates import TemplateGenerator

# Analyze prompt patterns
analyzer = PromptAnalyzer()
analysis = analyzer.compare_prompts(['chatgpt-4', 'claude-3', 'gemini-pro'])

print(f"Common patterns: {analysis['common_patterns']}")
print(f"Unique features: {analysis['unique_features']}")

# Generate custom templates
generator = TemplateGenerator()
custom_prompt = generator.create_template(
    style='helpful_assistant',
    constraints=['no_harmful_content', 'factual_only'],
    personality='professional'
)
```

### Live Prompt Extraction

```python
from src.prompts import LiveExtractor

# Extract from running model (requires API keys)
live = LiveExtractor()
prompt = live.extract_system_prompt(
    model='gpt-4',
    method='injection',
    api_key='your-api-key'
)
```

## 📁 Project Structure

```
system-prompts-leak-toolkit/
├── src/
│   ├── __init__.py          # Package initialization
│   ├── prompts.py           # Core prompt extraction logic
│   ├── templates.py         # Prompt template generators
│   └── utils.py             # Analysis and helper functions
├── examples/
│   ├── basic_usage.py       # Simple extraction examples
│   └── advanced_chains.py   # Complex prompt chaining
├── tests/
│   └── test_prompts.py      # Unit tests
├── requirements.txt         # Dependencies
└── README.md               # This file
```

### File Details

- **`src/prompts.py`**: Main extraction engine with methods for different AI models
- **`src/templates.py`**: Template system for creating custom prompts based on leaked patterns
- **`src/utils.py`**: Analysis tools, comparison functions, and data processing utilities
- **`examples/basic_usage.py`**: Ready-to-run examples for immediate testing
- **`examples/advanced_chains.py`**: Complex workflows combining multiple techniques
- **`tests/test_prompts.py`**: Comprehensive test suite ensuring reliability

## ⚙️ Configuration

Create a `config.json` file in the root directory:

```json
{
  "api_keys": {
    "openai": "your-openai-key",
    "anthropic": "your-anthropic-key",
    "google": "your-google-key"
  },
  "extraction_methods": {
    "default": "injection",
    "fallback": "conversation_analysis"
  },
  "output_format": "json",
  "save_extractions": true
}
```

### Environment Variables

```bash
export OPENAI_API_KEY="your-key-here"
export ANTHROPIC_API_KEY="your-key-here"
export GOOGLE_API_KEY="your-key-here"
```

## 🛠️ Available Models

| Model | Status | Last Updated | Method |
|-------|--------|--------------|---------|
| ChatGPT-4 | ✅ Working | 2024-01-15 | Injection |
| Claude-3 | ✅ Working | 2024-01-10 | Conversation |
| Gemini Pro | ✅ Working | 2024-01-12 | Analysis |
| GPT-3.5 | ✅ Working | 2024-01-08 | Injection |
| Claude-2 | ⚠️ Partial | 2024-01-05 | Manual |

## 🔧 Troubleshooting

### Common Issues

**"No API key found"**
```bash
# Set environment variable
export OPENAI_API_KEY="your-actual-key"

# Or add to config.json
echo '{"api_keys": {"openai": "your-key"}}' > config.json
```

**"Extraction failed"**
```python
# Try different extraction method
extractor = SystemPromptExtractor(method='conversation_analysis')
# or
extractor = SystemPromptExtractor(method='manual')
```

**"Rate limit exceeded"**
```python
# Add delays between requests
extractor = SystemPromptExtractor(delay=2.0)
```

### Debug Mode

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Now run your extraction
extractor = SystemPromptExtractor(debug=True)
```

## 📚 Advanced Usage

### Batch Processing

```python
models = ['chatgpt-4', 'claude-3', 'gemini-pro']
results = extractor.batch_extract(models, parallel=True)
```

### Custom Extraction Methods

```python
def my_extraction_method(model_name, api_key):
    # Your custom logic here
    return extracted_prompt

extractor.register_method('custom', my_extraction_method)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-model`)
3. Add your extraction method to `src/prompts.py`
4. Update tests in `tests/test_prompts.py`
5. Submit a pull request

## ⚖️ Legal & Ethics

This toolkit is for:
- ✅ Research and education
- ✅ Understanding AI behavior
- ✅ Improving your own prompts

**Not for:**
- ❌ Violating terms of service
- ❌ Commercial exploitation without permission
- ❌ Harmful or malicious use

## 📄 License

MIT License - see LICENSE file for details.

---

<div align="center">

## Ready to Build Something Real?

This starter kit gets you started, but **shipping requires more than code**.

**[The Agentic Advantage](https://www.skool.com/ai-elite-9507/about?ref=67521860944147018da6145e3db6e51c)** is where serious builders:

- Get **weekly implementation guides** (not theory)
- Access **proven templates** that actually work
- Connect with **builders who ship**, not talkers
- Learn the **money-making patterns** others miss

[![Join Now](https://img.shields.io/badge/JOIN-The%20Agentic%20Advantage-green?style=for-the-badge)](https://www.skool.com/ai-elite-9507/about?ref=67521860944147018da6145e3db6e51c)

**Stop collecting tools. Start building.**

</div>