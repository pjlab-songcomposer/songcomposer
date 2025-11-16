"""
🎼 IMPLEMENTAÇÃO DO SISTEMA DE AGENTES MUSICAIS PARA SUNO V5

Este arquivo contém a implementação completa do sistema multi-agente
para composição musical usando Claude 3.5 Sonnet e Suno v5.

Estrutura:
1. Base Classes
2. Knowledge Base (Escalas, Acordes, Progressões, Gêneros)
3. Agentes Individuais (6 agentes)
4. Orquestrador
5. Integração Suno v5
6. Exemplos de Uso
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import json
import logging
from anthropic import Anthropic

# ============================================================================
# 1. CONFIGURAÇÃO E LOGGING
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# 2. KNOWLEDGE BASE - TEORIA MUSICAL
# ============================================================================

class MusicKnowledge:
    """Centraliza todo o conhecimento de teoria musical"""

    # Escalas e Modos
    SCALES = {
        'major': [0, 2, 4, 5, 7, 9, 11],
        'minor_natural': [0, 2, 3, 5, 7, 8, 10],
        'minor_harmonic': [0, 2, 3, 5, 7, 8, 11],
        'minor_melodic': [0, 2, 3, 5, 7, 9, 11],
        'pentatonic_major': [0, 2, 4, 7, 9],
        'pentatonic_minor': [0, 3, 5, 7, 10],
        'blues': [0, 3, 5, 6, 7, 10],
        'dorian': [0, 2, 3, 5, 7, 9, 10],
        'phrygian': [0, 1, 3, 5, 7, 8, 10],
        'lydian': [0, 2, 4, 6, 7, 9, 11],
        'mixolydian': [0, 2, 4, 5, 7, 9, 10],
        'aeolian': [0, 2, 3, 5, 7, 8, 10],
        'locrian': [0, 1, 3, 5, 6, 8, 10],
        'chromatic': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    }

    # Acordes
    CHORDS = {
        'major': [0, 4, 7],
        'minor': [0, 3, 7],
        'diminished': [0, 3, 6],
        'augmented': [0, 4, 8],
        'sus2': [0, 2, 7],
        'sus4': [0, 5, 7],
        'major7': [0, 4, 7, 11],
        'minor7': [0, 3, 7, 10],
        'dominant7': [0, 4, 7, 10],
        'major6': [0, 4, 7, 9],
        'minor6': [0, 3, 7, 9],
        'diminished7': [0, 3, 6, 9],
        'half_diminished7': [0, 3, 6, 10],
        'augmented7': [0, 4, 8, 10],
    }

    # Progressões Harmônicas
    PROGRESSIONS = {
        'pop_basic': ['I', 'V', 'vi', 'IV'],
        'pop_classic': ['I', 'vi', 'IV', 'V'],
        'blues': ['I7', 'I7', 'I7', 'I7', 'IV7', 'IV7', 'I7', 'I7',
                  'V7', 'IV7', 'I7', 'V7'],
        'jazz_251': ['ii7', 'V7', 'Imaj7'],
        'jazz_turnaround': ['Imaj7', 'vi7', 'ii7', 'V7'],
        'pachelbel': ['I', 'V', 'vi', 'iii', 'IV', 'I', 'IV', 'V'],
        'royal_road': ['IV', 'V', 'iii', 'vi'],
        'andalusian': ['i', 'VII', 'VI', 'V'],
        'rock_basic': ['I', 'IV', 'V'],
        'rock_modern': ['I', 'bVII', 'IV'],
    }

    # Gêneros Musicais
    GENRES = {
        'pop': {
            'tempo': (100, 130),
            'time_signature': '4/4',
            'scales': ['major', 'minor_natural'],
            'progressions': ['pop_basic', 'pop_classic'],
            'structure': 'pop_modern',
            'vocal_range': ('C3', 'C5'),
            'instruments': ['vocals', 'drums', 'bass', 'guitar', 'synth'],
            'production': ['Polished', 'Clean', 'Compressed'],
        },
        'tropical_house': {
            'tempo': (100, 115),
            'time_signature': '4/4',
            'scales': ['major', 'pentatonic_major'],
            'progressions': ['pop_basic'],
            'structure': 'edm',
            'vocal_range': ('G3', 'G5'),
            'instruments': ['synth_pads', 'marimba', 'tropical_percussion',
                          'deep_bass', 'piano'],
            'production': ['Sidechain', 'Reverb', 'Delay', 'Bright'],
        },
        'rock': {
            'tempo': (110, 140),
            'time_signature': '4/4',
            'scales': ['pentatonic_minor', 'blues'],
            'progressions': ['rock_basic', 'rock_modern'],
            'structure': 'verse_chorus',
            'vocal_range': ('E3', 'E5'),
            'instruments': ['electric_guitar', 'bass', 'drums', 'vocals'],
            'production': ['Distorted', 'Loud', 'Punchy'],
        },
        'jazz': {
            'tempo': (80, 180),
            'time_signature': '4/4',
            'scales': ['dorian', 'mixolydian', 'blues'],
            'progressions': ['jazz_251', 'jazz_turnaround'],
            'structure': 'aaba',
            'vocal_range': ('A2', 'A4'),
            'instruments': ['piano', 'bass', 'drums', 'saxophone'],
            'production': ['Natural', 'Dynamic', 'Live'],
        },
        'edm': {
            'tempo': (120, 140),
            'time_signature': '4/4',
            'scales': ['minor_harmonic', 'phrygian'],
            'progressions': ['pop_basic'],
            'structure': 'edm',
            'vocal_range': ('G3', 'G5'),
            'instruments': ['synth_lead', 'synth_bass', 'drums', 'pad'],
            'production': ['Sidechain', 'Reverb', 'Filter', 'Loud'],
        },
    }

    # Estruturas de Música
    STRUCTURES = {
        'pop_modern': {
            'sections': ['Intro', 'Verse1', 'Pre-Chorus', 'Chorus',
                        'Verse2', 'Pre-Chorus', 'Chorus',
                        'Bridge', 'Chorus', 'Outro'],
            'bars': [8, 16, 8, 16, 16, 8, 16, 8, 16, 8]
        },
        'verse_chorus': {
            'sections': ['Intro', 'Verse1', 'Chorus', 'Verse2',
                        'Chorus', 'Bridge', 'Chorus', 'Outro'],
            'bars': [8, 16, 16, 16, 16, 8, 16, 8]
        },
        'aaba': {
            'sections': ['A', 'A', 'B', 'A'],
            'bars': [8, 8, 8, 8]
        },
        'edm': {
            'sections': ['Intro', 'Buildup1', 'Drop1', 'Breakdown',
                        'Buildup2', 'Drop2', 'Outro'],
            'bars': [16, 16, 32, 16, 16, 32, 16]
        },
    }

    # Características por Seção
    SECTION_CHARACTERISTICS = {
        'intro': {'energy': 0.3, 'complexity': 0.2, 'density': 0.4},
        'verse': {'energy': 0.5, 'complexity': 0.4, 'density': 0.5},
        'pre_chorus': {'energy': 0.7, 'complexity': 0.5, 'density': 0.6},
        'chorus': {'energy': 0.9, 'complexity': 0.6, 'density': 0.8},
        'bridge': {'energy': 0.6, 'complexity': 0.7, 'density': 0.6},
        'breakdown': {'energy': 0.3, 'complexity': 0.3, 'density': 0.3},
        'buildup': {'energy': 0.8, 'complexity': 0.6, 'density': 0.7},
        'drop': {'energy': 1.0, 'complexity': 0.8, 'density': 1.0},
        'outro': {'energy': 0.3, 'complexity': 0.3, 'density': 0.4},
    }

    # Princípios Melódicos
    MELODIC_PRINCIPLES = {
        'stepwise_motion': 'Preferir movimentos de grau (2ª)',
        'leap_resolution': 'Saltos grandes devem resolver por grau conjunto',
        'climax': 'Ponto alto da melodia deve aparecer uma vez',
        'repetition': 'Repetir motivos para coesão',
        'variation': 'Variar motivos para manter interesse',
        'range': 'Manter dentro de 1.5 oitavas',
    }


# ============================================================================
# 3. SCHEMAS E DATA CLASSES
# ============================================================================

@dataclass
class UserRequest:
    """Schema de requisição do usuário"""
    text: str
    genre_hint: Optional[str] = None
    mood: Optional[str] = None
    language: str = "english"
    duration: str = "3-4 minutes"


@dataclass
class TheoryAnalysis:
    """Output do Agente Teórico"""
    genre: str
    subgenre: str
    key: str
    tempo: int
    time_signature: str
    scales_to_use: List[str]
    structure: Dict[str, Any]
    mood_characteristics: Dict[str, float]
    production_hints: Dict[str, Any]


@dataclass
class HarmonyAnalysis:
    """Output do Agente Harmonizador"""
    progressions_by_section: Dict[str, Dict[str, Any]]
    bass_notes: Dict[str, List[str]]
    voice_leading: Dict[str, Any]
    tension_points: List[Dict[str, Any]]


@dataclass
class MelodyAnalysis:
    """Output do Agente Melodista"""
    melodies_by_section: Dict[str, Dict[str, Any]]
    hooks: List[Dict[str, Any]]
    melodic_techniques: List[str]


@dataclass
class LyricAnalysis:
    """Output do Agente Lírico"""
    title: str
    lyrics_by_section: Dict[str, Dict[str, Any]]
    theme_development: Dict[str, Any]
    vocabulary_analysis: Dict[str, Any]


@dataclass
class ProductionAnalysis:
    """Output do Agente Produtor"""
    arrangement: Dict[str, Dict[str, Any]]
    suno_prompt: str
    production_notes: Dict[str, Any]


@dataclass
class CriticEvaluation:
    """Output do Agente Crítico"""
    overall_score: float
    detailed_scores: Dict[str, float]
    strengths: List[str]
    weaknesses: List[str]
    suggestions: List[str]
    approval: bool
    ready_for_suno: bool


# ============================================================================
# 4. BASE AGENT CLASS
# ============================================================================

class BaseAgent(ABC):
    """Classe base para todos os agentes musicais"""

    def __init__(
        self,
        name: str,
        model: str = "claude-3-5-sonnet-20241022",
        api_key: Optional[str] = None
    ):
        self.name = name
        self.model = model
        self.client = Anthropic(api_key=api_key)
        self.knowledge = MusicKnowledge()
        self.logger = logging.getLogger(f"Agent.{name}")

    @abstractmethod
    def _build_prompt(self, input_data: Dict) -> str:
        """Constrói prompt específico do agente"""
        pass

    @abstractmethod
    def process(self, input_data: Dict) -> Dict:
        """Processa input e retorna output"""
        pass

    def _call_llm(self, prompt: str, max_tokens: int = 4000) -> str:
        """Chama o LLM com o prompt"""
        try:
            self.logger.info(f"{self.name} fazendo chamada ao LLM...")
            message = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=0.7,
                messages=[{"role": "user", "content": prompt}]
            )
            response = message.content[0].text
            self.logger.info(f"{self.name} recebeu resposta do LLM")
            return response
        except Exception as e:
            self.logger.error(f"Erro ao chamar LLM: {e}")
            raise

    def _parse_json_response(self, response: str) -> Dict:
        """Parse JSON da resposta do LLM"""
        try:
            # Tentar encontrar JSON no response
            start = response.find('{')
            end = response.rfind('}') + 1
            if start != -1 and end > start:
                json_str = response[start:end]
                return json.loads(json_str)
            else:
                raise ValueError("Nenhum JSON válido encontrado na resposta")
        except json.JSONDecodeError as e:
            self.logger.error(f"Erro ao parsear JSON: {e}")
            self.logger.error(f"Response: {response}")
            raise


# ============================================================================
# 5. AGENTE 1: TEÓRICO MUSICAL
# ============================================================================

class TheoryAgent(BaseAgent):
    """Agente especializado em análise teórica e definição de parâmetros"""

    def __init__(self, api_key: Optional[str] = None):
        super().__init__(name="TheoryAgent", api_key=api_key)

    def _build_prompt(self, input_data: Dict) -> str:
        user_request = input_data.get('user_request', '')

        return f"""Você é um especialista em teoria musical com conhecimento profundo de
gêneros, escalas, progressões e estruturas musicais.

Analise este pedido do usuário:
"{user_request}"

Baseado nesta knowledge base de gêneros:
{json.dumps(self.knowledge.GENRES, indent=2)}

E estas estruturas musicais:
{json.dumps(self.knowledge.STRUCTURES, indent=2)}

Defina os parâmetros musicais fundamentais:

1. **Gênero e Subgênero**: Identifique o gênero mais apropriado
2. **Tonalidade (Key)**: Escolha a tonalidade adequada ao mood
3. **Tempo (BPM)**: Defina o BPM apropriado
4. **Métrica**: Time signature (geralmente 4/4)
5. **Escalas**: Quais escalas usar na composição
6. **Estrutura**: Seções da música e número de compassos
7. **Mood**: Características emocionais (energy, valence, etc)
8. **Produção**: Instrumentação e estilo de produção

Responda APENAS com um JSON válido seguindo este schema:
{{
    "genre": "nome_do_genero",
    "subgenre": "subgenero_especifico",
    "key": "C_major",
    "tempo": 120,
    "time_signature": "4/4",
    "scales_to_use": ["major", "pentatonic_major"],
    "structure": {{
        "sections": ["Intro", "Verse1", ...],
        "bars_per_section": [8, 16, ...]
    }},
    "mood_characteristics": {{
        "energy": 0.8,
        "valence": 0.9,
        "danceability": 0.85
    }},
    "production_hints": {{
        "instruments": [...],
        "vocal_style": "bright_female",
        "effects": [...]
    }}
}}
"""

    def process(self, input_data: Dict) -> TheoryAnalysis:
        """Processa requisição e retorna análise teórica"""
        prompt = self._build_prompt(input_data)
        response = self._call_llm(prompt)
        data = self._parse_json_response(response)

        return TheoryAnalysis(
            genre=data['genre'],
            subgenre=data['subgenre'],
            key=data['key'],
            tempo=data['tempo'],
            time_signature=data['time_signature'],
            scales_to_use=data['scales_to_use'],
            structure=data['structure'],
            mood_characteristics=data['mood_characteristics'],
            production_hints=data['production_hints']
        )


# ============================================================================
# 6. AGENTE 2: HARMONIZADOR
# ============================================================================

class HarmonyAgent(BaseAgent):
    """Agente especializado em progressões harmônicas"""

    def __init__(self, api_key: Optional[str] = None):
        super().__init__(name="HarmonyAgent", api_key=api_key)

    def _build_prompt(self, input_data: Dict) -> str:
        theory = input_data.get('theory_analysis')

        return f"""Você é um especialista em harmonia musical e progressões de acordes.

Baseado nesta análise teórica:
- Gênero: {theory.genre}
- Tonalidade: {theory.key}
- Estrutura: {theory.structure['sections']}
- Mood: {theory.mood_characteristics}

Progressões disponíveis:
{json.dumps(self.knowledge.PROGRESSIONS, indent=2)}

Crie progressões harmônicas ESPECÍFICAS para cada seção da música.

Para cada seção, defina:
1. Acordes específicos (não apenas graus romanos, mas cifras completas)
2. Quantos compassos por acorde
3. Função harmônica (tensão, resolução, etc)
4. Notas do baixo

Seja criativo mas coerente ao gênero {theory.genre}.

Responda APENAS com JSON válido:
{{
    "intro_progression": {{
        "chords": ["Cmaj7", "Am7", "Fmaj7", "G"],
        "bars_per_chord": [2, 2, 2, 2],
        "function": "establish_key"
    }},
    "verse_progression": {{ ... }},
    "pre_chorus_progression": {{ ... }},
    "chorus_progression": {{ ... }},
    "bridge_progression": {{ ... }},
    "bass_notes": {{
        "verse": ["C", "G", "A", "F"],
        "chorus": [...]
    }},
    "tension_points": [
        {{"bar": 24, "chord": "G7", "type": "dominant_tension"}}
    ]
}}
"""

    def process(self, input_data: Dict) -> HarmonyAnalysis:
        prompt = self._build_prompt(input_data)
        response = self._call_llm(prompt)
        data = self._parse_json_response(response)

        return HarmonyAnalysis(
            progressions_by_section=data,
            bass_notes=data.get('bass_notes', {}),
            voice_leading=data.get('voice_leading', {}),
            tension_points=data.get('tension_points', [])
        )


# ============================================================================
# 7. AGENTE 3: MELODISTA
# ============================================================================

class MelodyAgent(BaseAgent):
    """Agente especializado em composição melódica"""

    def __init__(self, api_key: Optional[str] = None):
        super().__init__(name="MelodyAgent", api_key=api_key)

    def _build_prompt(self, input_data: Dict) -> str:
        theory = input_data.get('theory_analysis')
        harmony = input_data.get('harmony_analysis')

        return f"""Você é um compositor especializado em criar melodias memoráveis.

Contexto Musical:
- Tonalidade: {theory.key}
- Escalas: {theory.scales_to_use}
- BPM: {theory.tempo}
- Progressões: Ver abaixo

Progressões Harmônicas:
{json.dumps(harmony.progressions_by_section, indent=2)}

Princípios Melódicos a seguir:
{json.dumps(self.knowledge.MELODIC_PRINCIPLES, indent=2)}

Componha melodias para as principais seções:

1. **Verso**: Melodia mais contida, range menor
2. **Pré-Refrão**: Construir tensão melodicamente
3. **Refrão**: HOOK FORTE - melodia mais alta e memorável
4. **Bridge**: Contraste melódico

Para cada seção, especifique:
- Motivo principal (sequência de notas)
- Contorno melódico (ascending, descending, arch, etc)
- Range de notas (nota mais baixa e mais alta)
- Ritmo (padrão rítmico)
- Nota de clímax (se aplicável)

Responda APENAS com JSON:
{{
    "verse_melody": {{
        "motif": "C4-E4-G4",
        "contour": "ascending_then_static",
        "range": ["C4", "A4"],
        "rhythm": "syncopated_8th",
        "characteristics": {{"singability": 0.9}}
    }},
    "chorus_melody": {{
        "motif": "...",
        "climax_note": "C5",
        "catchiness_score": 0.92
    }},
    ...
}}
"""

    def process(self, input_data: Dict) -> MelodyAnalysis:
        prompt = self._build_prompt(input_data)
        response = self._call_llm(prompt)
        data = self._parse_json_response(response)

        return MelodyAnalysis(
            melodies_by_section=data,
            hooks=[data.get('chorus_melody', {})],
            melodic_techniques=[]
        )


# ============================================================================
# 8. AGENTE 4: LÍRICO
# ============================================================================

class LyricAgent(BaseAgent):
    """Agente especializado em escrita de letras"""

    def __init__(self, api_key: Optional[str] = None):
        super().__init__(name="LyricAgent", api_key=api_key)

    def _build_prompt(self, input_data: Dict) -> str:
        theme = input_data.get('theme', '')
        theory = input_data.get('theory_analysis')
        melody = input_data.get('melody_analysis')

        return f"""Você é um letrista profissional especializado em criar letras poéticas.

Tema da música: "{theme}"
Gênero: {theory.genre}
Mood: {theory.mood_characteristics}
Estrutura: {theory.structure['sections']}
Idioma: English

Melodia do Refrão (para casar sílabas):
{json.dumps(melody.melodies_by_section.get('chorus_melody', {}), indent=2)}

Crie uma letra completa com:

1. **Título cativante**
2. **Verso 1**: Estabelece a história/cenário
3. **Pré-Refrão**: Constrói antecipação
4. **Refrão**: HOOK VERBAL forte e repetível
5. **Verso 2**: Desenvolve a história
6. **Bridge**: Mudança de perspectiva ou twist
7. **Refrão Final**: Pode ter ad-libs extras

Requisitos:
- Esquema de rimas consistente (ABAB, AABB, etc)
- Imagens poéticas vívidas
- Linguagem simples e natural
- Casar sílabas com a melodia
- Hook verbal memorável no refrão

Responda APENAS com JSON:
{{
    "title": "Song Title",
    "verse1": {{
        "lyrics": ["Line 1", "Line 2", "Line 3", "Line 4"],
        "rhyme_scheme": "ABAB"
    }},
    "pre_chorus": {{ ... }},
    "chorus": {{
        "lyrics": [...],
        "hook_phrase": "the main hook"
    }},
    "verse2": {{ ... }},
    "bridge": {{ ... }}
}}
"""

    def process(self, input_data: Dict) -> LyricAnalysis:
        prompt = self._build_prompt(input_data)
        response = self._call_llm(prompt)
        data = self._parse_json_response(response)

        return LyricAnalysis(
            title=data.get('title', 'Untitled'),
            lyrics_by_section=data,
            theme_development={},
            vocabulary_analysis={}
        )


# ============================================================================
# 9. AGENTE 5: PRODUTOR (GERA PROMPT SUNO)
# ============================================================================

class ProducerAgent(BaseAgent):
    """Agente especializado em produção e geração de prompt Suno v5"""

    def __init__(self, api_key: Optional[str] = None):
        super().__init__(name="ProducerAgent", api_key=api_key)

    def _build_prompt(self, input_data: Dict) -> str:
        theory = input_data['theory_analysis']
        harmony = input_data['harmony_analysis']
        melody = input_data['melody_analysis']
        lyrics = input_data['lyrics_analysis']

        return f"""Você é um produtor musical expert em criar prompts para Suno v5.

DADOS DA COMPOSIÇÃO:

Teoria:
{json.dumps({
    'genre': theory.genre,
    'key': theory.key,
    'tempo': theory.tempo,
    'structure': theory.structure
}, indent=2)}

Letra:
{json.dumps(lyrics.lyrics_by_section, indent=2)}

Crie um prompt COMPLETO e DETALHADO para Suno v5 seguindo este formato:

[Genre Tags][Mood Tags]
[Vocal Style Description]
[{theory.tempo} BPM, {theory.time_signature}, {theory.key}]

[Intro - Production Notes]
(Instrumental description)

[Verse 1 - Production Notes]
{{Letra do verso 1 aqui}}
(Vocal directions)

[Pre-Chorus - Production Notes]
{{Letra do pré-refrão}}
(Directions)

[Chorus - Production Notes]
{{Letra do refrão}}
(Backing vocals, ad-libs)

... e assim por diante para todas as seções

REGRAS IMPORTANTES:
1. Tags de gênero no início: [Tropical House][Summer Pop][Uplifting]
2. Vocal style: [Bright Female Vocals, Catchy]
3. BPM e key sempre especificados
4. Marcadores de seção: [Intro], [Verse 1], [Chorus], etc
5. Notas de produção entre parênteses: (Rising synth), (Bass drop)
6. Letra completa linha por linha
7. Indicações vocais: (Whoah-oh-oh), (Yeah-yeah)

Responda com JSON contendo o prompt completo:
{{
    "suno_prompt": "O prompt completo formatado...",
    "arrangement_notes": {{
        "intro": "descrição do arranjo do intro",
        "verse": "..."
    }}
}}
"""

    def process(self, input_data: Dict) -> ProductionAnalysis:
        prompt = self._build_prompt(input_data)
        response = self._call_llm(prompt, max_tokens=6000)
        data = self._parse_json_response(response)

        return ProductionAnalysis(
            arrangement=data.get('arrangement_notes', {}),
            suno_prompt=data.get('suno_prompt', ''),
            production_notes={}
        )


# ============================================================================
# 10. AGENTE 6: CRÍTICO
# ============================================================================

class CriticAgent(BaseAgent):
    """Agente especializado em avaliar qualidade musical"""

    def __init__(self, api_key: Optional[str] = None):
        super().__init__(name="CriticAgent", api_key=api_key)

    def _build_prompt(self, input_data: Dict) -> str:
        return f"""Você é um crítico musical experiente que avalia composições.

Avalie criticamente esta composição completa:

{json.dumps(input_data, indent=2, default=str)}

Critérios de avaliação (nota 0-10 para cada):
1. **Melody Catchiness**: Quão memorável é a melodia?
2. **Harmonic Coherence**: As progressões fazem sentido?
3. **Lyric Quality**: Qualidade poética e adequação
4. **Production Suitability**: O arranjo é apropriado?
5. **Genre Authenticity**: Autêntico ao gênero?
6. **Originality**: Quão original/único é?
7. **Commercial Potential**: Potencial de sucesso?

Identifique:
- **Pontos fortes** (mínimo 3)
- **Pontos fracos** (mínimo 2)
- **Sugestões específicas** de melhoria (mínimo 3)

Decisão final:
- APPROVED: Enviar para Suno
- REVISE: Precisa melhorias

Responda APENAS com JSON:
{{
    "overall_score": 8.5,
    "detailed_scores": {{
        "melody_catchiness": 9.0,
        "harmonic_coherence": 8.5,
        ...
    }},
    "strengths": ["...", "...", "..."],
    "weaknesses": ["...", "..."],
    "suggestions": ["...", "...", "..."],
    "approval": true,
    "ready_for_suno": true
}}
"""

    def process(self, input_data: Dict) -> CriticEvaluation:
        prompt = self._build_prompt(input_data)
        response = self._call_llm(prompt)
        data = self._parse_json_response(response)

        return CriticEvaluation(
            overall_score=data.get('overall_score', 0),
            detailed_scores=data.get('detailed_scores', {}),
            strengths=data.get('strengths', []),
            weaknesses=data.get('weaknesses', []),
            suggestions=data.get('suggestions', []),
            approval=data.get('approval', False),
            ready_for_suno=data.get('ready_for_suno', False)
        )


# ============================================================================
# 11. ORQUESTRADOR PRINCIPAL
# ============================================================================

class MusicOrchestrator:
    """Coordena todos os agentes para composição completa"""

    def __init__(self, anthropic_api_key: str, suno_api_key: Optional[str] = None):
        self.logger = logging.getLogger("Orchestrator")

        # Inicializar todos os agentes
        self.theory_agent = TheoryAgent(api_key=anthropic_api_key)
        self.harmony_agent = HarmonyAgent(api_key=anthropic_api_key)
        self.melody_agent = MelodyAgent(api_key=anthropic_api_key)
        self.lyric_agent = LyricAgent(api_key=anthropic_api_key)
        self.producer_agent = ProducerAgent(api_key=anthropic_api_key)
        self.critic_agent = CriticAgent(api_key=anthropic_api_key)

        # Cliente Suno (se API key fornecida)
        self.suno_client = None
        if suno_api_key:
            # self.suno_client = SunoV5Client(suno_api_key)
            pass

    def compose(
        self,
        user_request: str,
        max_iterations: int = 3,
        auto_generate: bool = False
    ) -> Dict:
        """
        Pipeline completo de composição

        Args:
            user_request: Descrição do que o usuário quer
            max_iterations: Quantas vezes tentar se crítico rejeitar
            auto_generate: Se True, gera automaticamente no Suno

        Returns:
            Dict com todos os resultados
        """

        self.logger.info("🎵 Iniciando composição musical...")
        self.logger.info(f"📝 Requisição: {user_request}")

        iteration = 0
        approved = False
        all_results = {}

        while not approved and iteration < max_iterations:
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"🔄 ITERAÇÃO {iteration + 1}/{max_iterations}")
            self.logger.info(f"{'='*60}\n")

            try:
                # 1. Análise Teórica
                self.logger.info("📚 Agente Teórico analisando...")
                theory_analysis = self.theory_agent.process({
                    'user_request': user_request
                })
                self.logger.info(f"✓ Gênero identificado: {theory_analysis.genre}")
                self.logger.info(f"✓ Tonalidade: {theory_analysis.key}")
                self.logger.info(f"✓ Tempo: {theory_analysis.tempo} BPM")

                # 2. Criação Harmônica
                self.logger.info("\n🎹 Agente Harmonizador criando progressões...")
                harmony_analysis = self.harmony_agent.process({
                    'theory_analysis': theory_analysis
                })
                self.logger.info("✓ Progressões harmônicas criadas")

                # 3. Composição Melódica
                self.logger.info("\n🎵 Agente Melodista compondo...")
                melody_analysis = self.melody_agent.process({
                    'theory_analysis': theory_analysis,
                    'harmony_analysis': harmony_analysis
                })
                self.logger.info("✓ Melodias compostas")

                # 4. Escrita de Letra
                self.logger.info("\n✍️ Agente Lírico escrevendo...")
                lyrics_analysis = self.lyric_agent.process({
                    'theme': user_request,
                    'theory_analysis': theory_analysis,
                    'melody_analysis': melody_analysis
                })
                self.logger.info(f"✓ Letra escrita: '{lyrics_analysis.title}'")

                # 5. Produção (Prompt Suno)
                self.logger.info("\n🎧 Agente Produtor gerando prompt Suno...")
                production_analysis = self.producer_agent.process({
                    'theory_analysis': theory_analysis,
                    'harmony_analysis': harmony_analysis,
                    'melody_analysis': melody_analysis,
                    'lyrics_analysis': lyrics_analysis
                })
                self.logger.info("✓ Prompt Suno v5 gerado")

                # 6. Crítica
                self.logger.info("\n🎯 Agente Crítico avaliando...")
                all_data = {
                    'theory': theory_analysis,
                    'harmony': harmony_analysis,
                    'melody': melody_analysis,
                    'lyrics': lyrics_analysis,
                    'production': production_analysis
                }
                critic_evaluation = self.critic_agent.process(all_data)

                self.logger.info(f"📊 Nota geral: {critic_evaluation.overall_score}/10")
                self.logger.info(f"✓ Pontos fortes: {len(critic_evaluation.strengths)}")
                self.logger.info(f"⚠ Pontos fracos: {len(critic_evaluation.weaknesses)}")

                # Armazenar resultados
                all_results = {
                    'theory': theory_analysis,
                    'harmony': harmony_analysis,
                    'melody': melody_analysis,
                    'lyrics': lyrics_analysis,
                    'production': production_analysis,
                    'critic': critic_evaluation,
                    'iteration': iteration + 1
                }

                # Verificar aprovação
                if critic_evaluation.approval and critic_evaluation.ready_for_suno:
                    approved = True
                    self.logger.info("\n✅ Composição APROVADA!")
                else:
                    self.logger.info("\n🔄 Composição REJEITADA, iterando...")
                    self.logger.info("Sugestões:")
                    for suggestion in critic_evaluation.suggestions:
                        self.logger.info(f"  - {suggestion}")
                    iteration += 1

            except Exception as e:
                self.logger.error(f"❌ Erro na iteração {iteration + 1}: {e}")
                raise

        if not approved:
            self.logger.warning(f"⚠️ Máximo de iterações ({max_iterations}) atingido")

        # Gerar no Suno se solicitado
        if approved and auto_generate and self.suno_client:
            self.logger.info("\n🎶 Gerando música no Suno v5...")
            # suno_result = self.suno_client.generate_song(
            #     prompt=all_results['production'].suno_prompt,
            #     title=all_results['lyrics'].title
            # )
            # all_results['suno_result'] = suno_result

        self.logger.info("\n" + "="*60)
        self.logger.info("🎉 COMPOSIÇÃO FINALIZADA!")
        self.logger.info("="*60)

        return all_results


# ============================================================================
# 12. INTEGRAÇÃO SUNO V5 (EXEMPLO)
# ============================================================================

class SunoV5Client:
    """Cliente para Suno v5 API (implementação de exemplo)"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.suno.ai/v5"  # URL hipotética
        self.logger = logging.getLogger("SunoClient")

    def generate_song(
        self,
        prompt: str,
        title: Optional[str] = None,
        make_instrumental: bool = False
    ) -> Dict:
        """
        Gera música usando Suno v5

        Args:
            prompt: Prompt completo formatado
            title: Título da música
            make_instrumental: Se True, gera versão instrumental

        Returns:
            Dict com ID de geração e status
        """
        self.logger.info(f"Enviando prompt para Suno v5...")
        self.logger.info(f"Título: {title}")

        # Aqui você implementaria a chamada real à API do Suno
        # Por enquanto, retornamos um exemplo

        return {
            'generation_id': 'example_12345',
            'status': 'processing',
            'estimated_time': 60
        }


# ============================================================================
# 13. EXEMPLOS DE USO
# ============================================================================

def example_basic_usage():
    """Exemplo básico de uso do sistema"""

    # Configurar API keys (use variáveis de ambiente em produção)
    ANTHROPIC_API_KEY = "your_anthropic_key_here"
    SUNO_API_KEY = "your_suno_key_here"  # Opcional

    # Criar orquestrador
    orchestrator = MusicOrchestrator(
        anthropic_api_key=ANTHROPIC_API_KEY,
        suno_api_key=SUNO_API_KEY
    )

    # Requisição do usuário
    user_request = "Crie uma música alegre sobre verão e amor na praia"

    # Executar composição
    result = orchestrator.compose(
        user_request=user_request,
        max_iterations=3,
        auto_generate=False  # Não gerar automaticamente no Suno
    )

    # Resultados
    print("\n" + "="*60)
    print("RESULTADOS DA COMPOSIÇÃO")
    print("="*60)
    print(f"\nTítulo: {result['lyrics'].title}")
    print(f"Gênero: {result['theory'].genre}")
    print(f"Tonalidade: {result['theory'].key}")
    print(f"BPM: {result['theory'].tempo}")
    print(f"\nNota do Crítico: {result['critic'].overall_score}/10")
    print(f"\nPontos Fortes:")
    for strength in result['critic'].strengths:
        print(f"  ✓ {strength}")
    print(f"\nSugestões:")
    for suggestion in result['critic'].suggestions:
        print(f"  → {suggestion}")

    print(f"\n{'='*60}")
    print("PROMPT SUNO V5")
    print("="*60)
    print(result['production'].suno_prompt)


def example_individual_agents():
    """Exemplo usando agentes individualmente"""

    ANTHROPIC_API_KEY = "your_key_here"

    # Usar apenas o agente teórico
    print("Usando apenas Agente Teórico...")
    theory = TheoryAgent(api_key=ANTHROPIC_API_KEY)
    analysis = theory.process({
        'user_request': 'Crie uma balada triste de piano'
    })
    print(f"Gênero: {analysis.genre}")
    print(f"Tonalidade: {analysis.key}")
    print(f"BPM: {analysis.tempo}")


if __name__ == "__main__":
    # Executar exemplo
    print("""
    🎼 SISTEMA DE AGENTES MUSICAIS PARA SUNO V5
    ============================================

    Para executar, configure suas API keys:
    - ANTHROPIC_API_KEY
    - SUNO_API_KEY (opcional)

    Depois descomente uma das funções abaixo:
    """)

    # example_basic_usage()
    # example_individual_agents()
