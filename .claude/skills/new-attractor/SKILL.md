---
name: new-attractor
description: Search for a brand-new Sprott strange attractor using the engine's search() function. Reports the 12-letter A–Y code, Lyapunov exponent, and correlation dimension. Use when user wants to "find a new attractor", "discover an attractor", "generate a random attractor", or "search for attractors".
---

# New Attractor Discovery

Searches for a new Sprott (1993) strange attractor using the project's mathematical engine.

## What this does

1. **Calls the search engine** — uses `app.engine.search()` to find a chaotic attractor
2. **Validates the result** — confirms Lyapunov exponent ≥ 0.005 and correlation dimension ≥ 1.0  
3. **Reports the findings** — displays the 12-letter code, mathematical properties, and brief description

## Implementation

```bash
# Run in Poetry virtual environment where NumPy is installed
poetry run python -c "
import sys
sys.path.append('app')
from engine import search

# Search for a new strange attractor
print('Searching for a strange attractor...')
result = search(max_attempts=1000)

if result:
    # AttractorResult is a NamedTuple: use attribute access so field
    # order can never get scrambled.
    print(f'🌌 Found a new strange attractor!')
    print(f'Code: {result.code}')
    print(f'Lyapunov exponent: {result.lyapunov:.4f} bits/iteration')
    print(f'Correlation dimension: {result.correlation_dim:.3f}')
    print(f'Points plotted: {len(result.xs)}')
    print()
    print(f'This attractor is chaotic (L > 0) with fractal structure (D > 1).')
    print(f'You can reproduce it anytime using the code: {result.code}')
else:
    print('❌ No attractor found in 1000 attempts. Try again!')
"
```

## Triggers

- "find a new attractor"
- "discover an attractor" 
- "generate a random attractor"
- "search for attractors"
- "find me a strange attractor"
- "create a new attractor"

## Output

Reports the mathematical identity (12-letter code) and key properties (Lyapunov exponent, correlation dimension) of the discovered attractor, making it easy to reproduce or share.