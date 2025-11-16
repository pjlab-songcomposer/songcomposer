# 📚 Documentação - SongComposer AI Agent System

Esta pasta contém toda a documentação para o sistema de agentes AI de composição musical para Suno v5.

## 📁 Arquivos Disponíveis

### 1. `MUSIC_THEORY_AND_AI_AGENTS.md`
**Documentação Completa de Teoria Musical e Arquitetura**

Conteúdo:
- ✅ Conhecimento musical extraído do código atual do SongComposer
- ✅ Teoria musical fundamental completa (escalas, acordes, progressões)
- ✅ Arquitetura detalhada do sistema multi-agente (6 agentes)
- ✅ Detalhamento de cada agente (responsabilidades, inputs, outputs)
- ✅ Integração com Suno v5 (melhores práticas de prompting)
- ✅ Exemplos práticos de uso
- ✅ Referências e recursos adicionais

**Quando usar:**
- Para entender toda a teoria musical por trás do sistema
- Para estudar a arquitetura de agentes proposta
- Para referência de escalas, acordes e progressões
- Para aprender sobre prompting do Suno v5

---

### 2. `IMPLEMENTATION.py`
**Código de Implementação Completo**

Conteúdo:
- ✅ Knowledge Base (escalas, acordes, progressões, gêneros)
- ✅ Base classes e schemas
- ✅ Implementação dos 6 agentes:
  - `TheoryAgent` - Análise teórica
  - `HarmonyAgent` - Progressões harmônicas
  - `MelodyAgent` - Composição melódica
  - `LyricAgent` - Escrita de letras
  - `ProducerAgent` - Geração de prompt Suno
  - `CriticAgent` - Avaliação de qualidade
- ✅ `MusicOrchestrator` - Coordenador principal
- ✅ `SunoV5Client` - Cliente API Suno (exemplo)
- ✅ Exemplos de uso completos

**Quando usar:**
- Para implementar o sistema em seu projeto
- Para customizar agentes específicos
- Para integrar com Suno v5
- Como base para desenvolvimento

---

## 🚀 Quick Start

### Instalação de Dependências

```bash
# Criar ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Instalar dependências
pip install anthropic requests
```

### Uso Básico

```python
from docs.IMPLEMENTATION import MusicOrchestrator

# Configurar API keys
ANTHROPIC_API_KEY = "your_anthropic_key"
SUNO_API_KEY = "your_suno_key"  # Opcional

# Criar orquestrador
orchestrator = MusicOrchestrator(
    anthropic_api_key=ANTHROPIC_API_KEY,
    suno_api_key=SUNO_API_KEY
)

# Compor música
result = orchestrator.compose(
    user_request="Crie uma música alegre sobre verão",
    max_iterations=3,
    auto_generate=False
)

# Ver resultados
print(f"Título: {result['lyrics'].title}")
print(f"Gênero: {result['theory'].genre}")
print(f"Nota: {result['critic'].overall_score}/10")
print(f"\nPrompt Suno:\n{result['production'].suno_prompt}")
```

---

## 📖 Guia de Leitura Recomendado

### Para Desenvolvedores

1. **Comece aqui:** `README.md` (este arquivo)
2. **Entenda a arquitetura:** `MUSIC_THEORY_AND_AI_AGENTS.md` → Seção 3 (Arquitetura)
3. **Veja o código:** `IMPLEMENTATION.py` → Classes dos agentes
4. **Experimente:** Rode os exemplos em `IMPLEMENTATION.py`
5. **Customize:** Modifique agentes conforme suas necessidades

### Para Músicos/Compositores

1. **Comece aqui:** `README.md` (este arquivo)
2. **Aprenda teoria musical:** `MUSIC_THEORY_AND_AI_AGENTS.md` → Seção 2 (Teoria Musical)
3. **Veja exemplos:** `MUSIC_THEORY_AND_AI_AGENTS.md` → Seção 7 (Exemplos)
4. **Entenda Suno prompting:** `MUSIC_THEORY_AND_AI_AGENTS.md` → Seção 6 (Suno v5)
5. **Use o sistema:** Peça a um desenvolvedor para rodar ou rode você mesmo!

### Para Product Managers

1. **Overview:** `README.md` (este arquivo)
2. **Capacidades do sistema:** `MUSIC_THEORY_AND_AI_AGENTS.md` → Seção 1 (Visão Geral)
3. **Casos de uso:** `MUSIC_THEORY_AND_AI_AGENTS.md` → Seção 7 (Exemplos)
4. **Stack técnico:** `MUSIC_THEORY_AND_AI_AGENTS.md` → Seção 5.1 (Stack)

---

## 🎯 Principais Features

### ✨ Sistema Multi-Agente Inteligente

- **6 Agentes Especializados** trabalhando em conjunto
- **Feedback Loop** com agente crítico
- **Iteração Automática** até obter qualidade desejada

### 🎼 Knowledge Base Musical Completa

- **12+ Escalas** (maior, menor, pentatônica, modos gregos)
- **14+ Tipos de Acordes** (tríades, tétrades, extensões)
- **10+ Progressões Clássicas** (pop, jazz, blues, rock)
- **10+ Gêneros** com templates específicos
- **5+ Estruturas Musicais** (verso-refrão, AABA, EDM)

### 🎤 Geração Completa

- **Análise Teórica** (gênero, tonalidade, BPM, estrutura)
- **Progressões Harmônicas** por seção
- **Melodias Memoráveis** com hooks fortes
- **Letras Poéticas** casadas com melodia
- **Prompt Suno v5** otimizado e pronto para usar
- **Avaliação de Qualidade** com sugestões

---

## 🔧 Customização

### Adicionar Novo Gênero

Edite `IMPLEMENTATION.py`:

```python
# Em MusicKnowledge.GENRES
'seu_genero': {
    'tempo': (90, 120),
    'time_signature': '4/4',
    'scales': ['minor_natural', 'blues'],
    'progressions': ['i-iv-v'],
    'structure': 'verse_chorus',
    'vocal_range': ('C3', 'C5'),
    'instruments': ['guitar', 'bass', 'drums'],
    'production': ['Raw', 'Organic'],
}
```

### Adicionar Nova Progressão

```python
# Em MusicKnowledge.PROGRESSIONS
'sua_progressao': ['I', 'bVI', 'bIII', 'bVII']
```

### Customizar Agente

Herde da classe base e override os métodos:

```python
class CustomTheoryAgent(TheoryAgent):
    def _build_prompt(self, input_data: Dict) -> str:
        # Seu prompt customizado
        return "..."
```

---

## 📊 Estrutura de Dados

### Input do Usuário
```python
{
    "text": "Crie uma música alegre sobre verão",
    "genre_hint": "tropical house",  # Opcional
    "mood": "uplifting",             # Opcional
    "language": "english",           # Opcional
    "duration": "3-4 minutes"        # Opcional
}
```

### Output Final
```python
{
    'theory': TheoryAnalysis,      # Análise teórica
    'harmony': HarmonyAnalysis,    # Progressões
    'melody': MelodyAnalysis,      # Melodias
    'lyrics': LyricAnalysis,       # Letra
    'production': ProductionAnalysis,  # Prompt Suno
    'critic': CriticEvaluation,    # Avaliação
    'iteration': int               # Número de iterações
}
```

---

## 🎵 Workflow Completo

```
┌─────────────────────┐
│  User Request       │
│  "Summer song..."   │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Theory Agent       │
│  Genre: Tropical    │
│  Key: C Major       │
│  BPM: 120          │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Harmony Agent      │
│  Progression:       │
│  C - G - Am - F     │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Melody Agent       │
│  Hook: C5 climax    │
│  Catchy: 9.2/10     │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Lyric Agent        │
│  Title: Summer Love │
│  Verses + Chorus    │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Producer Agent     │
│  Suno Prompt        │
│  Full arrangement   │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Critic Agent       │
│  Score: 8.5/10      │
│  Approved: ✓        │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Suno v5 API        │
│  Generate Music     │
└─────────────────────┘
```

---

## 🐛 Troubleshooting

### Erro: "Nenhum JSON válido encontrado"

**Causa:** LLM não retornou JSON válido

**Solução:**
- Aumente `temperature` para 0.5 (mais determinístico)
- Enfatize "Responda APENAS com JSON" no prompt
- Adicione exemplo de JSON esperado no prompt

### Erro: "KeyError" ao acessar dados

**Causa:** Estrutura de resposta diferente do esperado

**Solução:**
- Use `.get()` ao invés de `[]` para acessar dicts
- Adicione validação com schemas (Pydantic)
- Log da resposta bruta para debug

### Nota do Crítico Sempre Baixa

**Causa:** Critérios muito rígidos ou problemas nos agentes

**Solução:**
- Revise prompts dos agentes
- Ajuste thresholds de aprovação
- Aumente `max_iterations`

---

## 💡 Dicas e Melhores Práticas

### 1. Use Variáveis de Ambiente para API Keys

```python
import os
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
```

### 2. Log Extensivamente

```python
import logging
logging.basicConfig(level=logging.INFO)
```

### 3. Cache de Resultados

Para economizar chamadas de API, cache resultados intermediários:

```python
import pickle

# Salvar
with open('result.pkl', 'wb') as f:
    pickle.dump(result, f)

# Carregar
with open('result.pkl', 'rb') as f:
    result = pickle.load(f)
```

### 4. Teste Agentes Individualmente

Antes de rodar o pipeline completo, teste cada agente:

```python
theory = TheoryAgent()
result = theory.process({'user_request': 'test'})
print(result)
```

### 5. Customize Prompts para Seu Caso de Uso

Os prompts são strings - modifique-os livremente!

---

## 📚 Recursos Adicionais

### Documentação de APIs

- [Anthropic Claude API](https://docs.anthropic.com)
- [Suno API](https://suno.ai/docs) (verificar documentação oficial)

### Teoria Musical

- [musictheory.net](https://www.musictheory.net)
- [hooktheory.com](https://www.hooktheory.com)
- [teoria.com](https://www.teoria.com)

### Python Music Libraries

- [music21](http://web.mit.edu/music21/)
- [pretty_midi](https://craffel.github.io/pretty-midi/)
- [mingus](https://github.com/bspaans/python-mingus)

---

## 🤝 Contribuindo

### Como Adicionar Conhecimento Musical

1. Edite `MusicKnowledge` class em `IMPLEMENTATION.py`
2. Adicione novas escalas, acordes ou progressões
3. Teste com exemplos
4. Documente em `MUSIC_THEORY_AND_AI_AGENTS.md`

### Como Melhorar Agentes

1. Identifique qual agente precisa melhoria
2. Refine o prompt em `_build_prompt()`
3. Teste isoladamente
4. Integre no pipeline completo
5. Compare resultados antes/depois

---

## 📝 TODO / Roadmap

- [ ] **Implementar integração real com Suno API**
- [ ] **Adicionar mais gêneros** (country, reggae, bossa nova)
- [ ] **Sistema de aprendizado** (preferências do usuário)
- [ ] **UI/UX** (Gradio ou Streamlit)
- [ ] **MIDI export** (além do Suno)
- [ ] **Batch generation** (múltiplas variações)
- [ ] **A/B testing** de prompts
- [ ] **Vector database** para knowledge retrieval
- [ ] **Fine-tuning** de modelos específicos
- [ ] **Análise de referências** (input de música similar)

---

## 📞 Suporte

Para questões ou problemas:

1. Consulte esta documentação
2. Revise o código em `IMPLEMENTATION.py`
3. Verifique logs de erro
4. Abra issue no repositório

---

## 📄 Licença

Apache 2.0 - Mesma licença do SongComposer original

---

## 🎉 Créditos

**Sistema desenvolvido por:** SongComposer AI Team

**Baseado em:**
- Paper: "SongComposer: A Large Language Model for Lyric and Melody Composition" (ACL 2025)
- Repositório original: [pjlab-songcomposer/songcomposer](https://github.com/pjlab-songcomposer/songcomposer)

**Tecnologias:**
- Anthropic Claude 3.5 Sonnet
- Suno v5 API
- Python 3.9+

---

**Última atualização:** 2025-11-16
**Versão da documentação:** 1.0

**Boa composição! 🎼🚀**
