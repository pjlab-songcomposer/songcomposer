# 🎼 Teoria Musical e Sistema de Agentes AI para Suno v5

**Documentação Completa - SongComposer Enhanced**

---

## 📚 Índice

1. [Conhecimento Musical Extraído do Código Atual](#1-conhecimento-musical-extraído-do-código-atual)
2. [Teoria Musical Fundamental](#2-teoria-musical-fundamental)
3. [Arquitetura de Sistema Multi-Agente](#3-arquitetura-de-sistema-multi-agente)
4. [Detalhamento dos Agentes](#4-detalhamento-dos-agentes)
5. [Implementação Técnica](#5-implementação-técnica)
6. [Integração com Suno v5](#6-integração-com-suno-v5)
7. [Exemplos Práticos](#7-exemplos-práticos)
8. [Referências e Recursos](#8-referências-e-recursos)

---

## 1. Conhecimento Musical Extraído do Código Atual

### 1.1 Elementos Musicais Identificados

O código atual do SongComposer implementa os seguintes conceitos musicais:

#### 🎵 Notas Musicais (Escala Cromática)

```python
base_tones = {
    'C' : 0,   # Dó
    'C#': 1,   # Dó sustenido
    'D' : 2,   # Ré
    'D#': 3,   # Ré sustenido
    'E' : 4,   # Mi
    'F' : 5,   # Fá
    'F#': 6,   # Fá sustenido
    'G' : 7,   # Sol
    'G#': 8,   # Sol sustenido
    'A' : 9,   # Lá
    'A#': 10,  # Lá sustenido
    'B' : 11,  # Si
}
```

**Cobertura:** 12 semitons da escala cromática ocidental
**Range:** -1 a 9 oitavas (11 oitavas totais = 132 notas possíveis)

#### ⏱️ Sistema de Duração

```python
def log_discretize(x, bins=512):
    """
    Converte durações contínuas em bins logarítmicos
    Range: -0.3s até 6s
    Bins: 512 valores discretos
    Bin 79: Silêncio/Rest especial
    """
    eps = 1
    x_min = np.log(eps - 0.3)
    x_max = np.log(6 + eps)
    x = min(6, x)
    x = max(-0.3, x)
    x = np.log(x + eps)
    x = (x - x_min) / (x_max - x_min) * (bins - 1)
    return np.round(x).astype(int)
```

**Características:**
- **Range temporal:** 0.7 até 6 segundos
- **Discretização:** 512 bins logarítmicos
- **Bin especial 79:** Representa silêncio/pausa
- **Vantagem:** Melhor resolução para durações curtas (notas rápidas)

#### 🎼 Estrutura de Representação

```
Formato de linha musical:
{character},{notes},{durations},{rest_duration}

Exemplo:
爱,<C4>,<110>,<92>

Onde:
- 爱: Caractere da letra (chinês/inglês)
- <C4>: Nota (Dó na 4ª oitava)
- <110>: Duração da nota (bin 110)
- <92>: Duração do silêncio após a nota (bin 92)
```

#### 🎹 Parâmetros MIDI

```python
# Em dict2midi()
note_obj = pretty_midi.Note(
    velocity=100,        # Intensidade fixada em 100
    pitch=note_number,   # MIDI pitch (0-127)
    start=current_time,  # Tempo de início
    end=current_time + notes_duration
)
```

**Limitações Identificadas:**
- ❌ Velocity fixo (sem dinâmica)
- ❌ Sem suporte a acordes explícitos
- ❌ Sem informação de tonalidade
- ❌ Sem progressões harmônicas
- ❌ Estrutura simples (apenas "linhas")

### 1.2 Análise de Gaps

| Conceito Musical | Implementado | Prioridade para Adicionar |
|------------------|--------------|---------------------------|
| Notas básicas | ✅ Completo | - |
| Oitavas | ✅ Completo | - |
| Durações | ✅ Sofisticado | - |
| **Escalas** | ❌ Ausente | 🔴 Alta |
| **Acordes** | ❌ Ausente | 🔴 Alta |
| **Progressões** | ❌ Ausente | 🔴 Alta |
| **Tonalidade** | ❌ Ausente | 🟡 Média |
| **Forma musical** | 🟡 Básica | 🟡 Média |
| **Ritmo** | 🟡 Implícito | 🟡 Média |
| **Dinâmica** | ❌ Ausente | 🟢 Baixa |
| **Articulação** | ❌ Ausente | 🟢 Baixa |
| **Gênero** | ❌ Ausente | 🔴 Alta |

---

## 2. Teoria Musical Fundamental

### 2.1 Escalas e Modos

#### Escalas Maiores e Menores

```python
SCALES = {
    # Escalas Básicas
    'major': [0, 2, 4, 5, 7, 9, 11],
    # Intervalos: T T S T T T S
    # Exemplo C major: C D E F G A B

    'minor_natural': [0, 2, 3, 5, 7, 8, 10],
    # Intervalos: T S T T S T T
    # Exemplo A minor: A B C D E F G

    'minor_harmonic': [0, 2, 3, 5, 7, 8, 11],
    # Como menor natural, mas 7ª maior (sensível)
    # Exemplo A harmonic: A B C D E F G#

    'minor_melodic': [0, 2, 3, 5, 7, 9, 11],
    # Ascendente como maior com 3ª menor
    # Exemplo A melodic: A B C D E F# G#
}
```

**Legenda:**
- **T** = Tom (2 semitons)
- **S** = Semitom (1 semitom)

#### Escalas Pentatônicas

```python
PENTATONIC_SCALES = {
    'pentatonic_major': [0, 2, 4, 7, 9],
    # C major pentatonic: C D E G A
    # Uso: Pop, country, rock, folk

    'pentatonic_minor': [0, 3, 5, 7, 10],
    # A minor pentatonic: A C D E G
    # Uso: Blues, rock, metal

    'blues': [0, 3, 5, 6, 7, 10],
    # Blues scale = pentatonic minor + blue note (b5)
    # A blues: A C D Eb E G
    # Uso: Blues, jazz, rock
}
```

**Características Pentatônicas:**
- ✅ Fáceis de usar (sem semitons diretos)
- ✅ Soam bem em qualquer ordem
- ✅ Ideal para improvisação
- ✅ Universais (presentes em muitas culturas)

#### Modos Gregos

```python
MODES = {
    'ionian': [0, 2, 4, 5, 7, 9, 11],      # = Escala maior
    # C Ionian: C D E F G A B
    # Caráter: Alegre, brilhante, completo
    # Uso: Pop, rock, música clássica

    'dorian': [0, 2, 3, 5, 7, 9, 10],
    # D Dorian: D E F G A B C
    # Caráter: Menor mas não triste, jazzístico
    # Uso: Jazz, fusion, funk

    'phrygian': [0, 1, 3, 5, 7, 8, 10],
    # E Phrygian: E F G A B C D
    # Caráter: Exótico, espanhol, obscuro
    # Uso: Flamenco, metal, música do Oriente Médio

    'lydian': [0, 2, 4, 6, 7, 9, 11],
    # F Lydian: F G A B C D E
    # Caráter: Sonhador, etéreo, mágico
    # Uso: Film scores, progressivo

    'mixolydian': [0, 2, 4, 5, 7, 9, 10],
    # G Mixolydian: G A B C D E F
    # Caráter: Alegre mas relaxado, bluesy
    # Uso: Rock, blues, folk

    'aeolian': [0, 2, 3, 5, 7, 8, 10],     # = Menor natural
    # A Aeolian: A B C D E F G
    # Caráter: Triste, melancólico
    # Uso: Pop, rock, metal

    'locrian': [0, 1, 3, 5, 6, 8, 10],
    # B Locrian: B C D E F G A
    # Caráter: Instável, dissonante
    # Uso: Raro, jazz experimental
}
```

**Como os Modos se Relacionam:**

```
C Ionian    = C D E F G A B
D Dorian    =   D E F G A B C
E Phrygian  =     E F G A B C D
F Lydian    =       F G A B C D E
G Mixolydian=         G A B C D E F
A Aeolian   =           A B C D E F G
B Locrian   =             B C D E F G A
```

Todos derivam da mesma escala de C maior, começando em diferentes graus.

### 2.2 Acordes

#### Tríades Fundamentais

```python
TRIADS = {
    'major': [0, 4, 7],
    # Intervalos: Tônica + 3ª maior (4 semitons) + 5ª justa (7 semitons)
    # C major: C E G
    # Caráter: Alegre, estável, completo

    'minor': [0, 3, 7],
    # Intervalos: Tônica + 3ª menor (3 semitons) + 5ª justa
    # C minor: C Eb G
    # Caráter: Triste, introspectivo

    'diminished': [0, 3, 6],
    # Intervalos: Tônica + 3ª menor + 5ª diminuta (6 semitons)
    # C diminished: C Eb Gb
    # Caráter: Tenso, instável, transitório

    'augmented': [0, 4, 8],
    # Intervalos: Tônica + 3ª maior + 5ª aumentada (8 semitons)
    # C augmented: C E G#
    # Caráter: Tenso, misterioso, ambíguo
}
```

#### Tétrades (Acordes de 4 Notas)

```python
SEVENTH_CHORDS = {
    'major7': [0, 4, 7, 11],
    # C major 7: C E G B
    # Caráter: Suave, jazzístico, sofisticado
    # Uso: Jazz, bossa nova, R&B

    'minor7': [0, 3, 7, 10],
    # C minor 7: C Eb G Bb
    # Caráter: Melancólico, jazzístico
    # Uso: Jazz, blues, soul

    'dominant7': [0, 4, 7, 10],
    # C7: C E G Bb
    # Caráter: Tenso, quer resolver
    # Uso: Blues, jazz, rock (acorde V7)

    'half_diminished7': [0, 3, 6, 10],
    # C half-diminished (Cm7b5): C Eb Gb Bb
    # Caráter: Tenso, triste
    # Uso: Jazz (acorde ii em menor)

    'diminished7': [0, 3, 6, 9],
    # C diminished 7: C Eb Gb A (Bbb)
    # Caráter: Muito tenso, simétrico
    # Uso: Passagens, transições
}
```

#### Suspensões e Extensões

```python
SUSPENDED_CHORDS = {
    'sus2': [0, 2, 7],
    # C sus2: C D G
    # Caráter: Aberto, ambíguo, etéreo

    'sus4': [0, 5, 7],
    # C sus4: C F G
    # Caráter: Tenso, quer resolver para maior

    # Extensões (9ª, 11ª, 13ª)
    'major9': [0, 4, 7, 11, 14],
    'minor9': [0, 3, 7, 10, 14],
    'dominant9': [0, 4, 7, 10, 14],
    'major11': [0, 4, 7, 11, 14, 17],
    'minor11': [0, 3, 7, 10, 14, 17],
    'dominant13': [0, 4, 7, 10, 14, 21],
}
```

### 2.3 Progressões Harmônicas

#### Progressões Pop/Rock

```python
POP_PROGRESSIONS = {
    'pop_basic': ['I', 'V', 'vi', 'IV'],
    # Em C: C - G - Am - F
    # Exemplos: "Let It Be", "Don't Stop Believin'", "Someone Like You"
    # Uso: Extremamente comum, hit formula

    'pop_classic': ['I', 'vi', 'IV', 'V'],
    # Em C: C - Am - F - G
    # Exemplos: "Blue Moon", "Stand By Me", doo-wop anos 50/60
    # Uso: Clássico vintage

    'pachelbel': ['I', 'V', 'vi', 'iii', 'IV', 'I', 'IV', 'V'],
    # Em C: C - G - Am - Em - F - C - F - G
    # Exemplo: Canon em D de Pachelbel
    # Uso: Música clássica, baladas

    'axis': ['I', 'bVII', 'IV', 'I'],
    # Em C: C - Bb - F - C
    # Exemplos: "Sweet Child O' Mine", rock
    # Uso: Rock clássico

    'royal_road': ['IV', 'V', 'iii', 'vi'],
    # Em C: F - G - Em - Am
    # Origem: J-pop, anime
    # Uso: Música japonesa, emotivo

    'andalusian': ['i', 'bVII', 'bVI', 'V'],
    # Em Am: Am - G - F - E
    # Origem: Flamenco, música espanhola
    # Uso: Exótico, dramático
}
```

#### Progressões Jazz

```python
JAZZ_PROGRESSIONS = {
    'ii_V_I': ['ii7', 'V7', 'Imaj7'],
    # Em C: Dm7 - G7 - Cmaj7
    # A PROGRESSÃO mais importante do jazz
    # Uso: Quasi obrigatório em jazz

    'iii_vi_ii_V': ['iii7', 'vi7', 'ii7', 'V7'],
    # Em C: Em7 - Am7 - Dm7 - G7
    # Turnaround (volta ao I)
    # Uso: Final de seções, loops

    'I_vi_ii_V': ['Imaj7', 'vi7', 'ii7', 'V7'],
    # Em C: Cmaj7 - Am7 - Dm7 - G7
    # Turnaround clássico
    # Uso: Standards de jazz

    'rhythm_changes': [
        'Imaj7', 'vi7', 'ii7', 'V7',
        'Imaj7', 'vi7', 'ii7', 'V7',
        'IVmaj7', 'IVm7', 'Imaj7', 'Imaj7',
        'ii7', 'V7', 'Imaj7', 'V7'
    ],
    # Baseado em "I Got Rhythm" de Gershwin
    # 32 compassos (AABA)
    # Uso: Bebop, jazz standards
}
```

#### Progressões Blues

```python
BLUES_PROGRESSIONS = {
    'blues_12bar': [
        'I7', 'I7', 'I7', 'I7',
        'IV7', 'IV7', 'I7', 'I7',
        'V7', 'IV7', 'I7', 'V7'
    ],
    # Em C: C7 (4 bars) - F7 (2) - C7 (2) - G7 - F7 - C7 - G7
    # A forma CLÁSSICA do blues
    # Uso: Blues, rock blues, jazz blues

    'minor_blues': [
        'i7', 'i7', 'i7', 'i7',
        'iv7', 'iv7', 'i7', 'i7',
        'V7', 'iv7', 'i7', 'V7'
    ],
    # Versão menor do 12-bar blues
    # Uso: Blues melancólico, jazz

    'quick_change_blues': [
        'I7', 'IV7', 'I7', 'I7',
        'IV7', 'IV7', 'I7', 'I7',
        'V7', 'IV7', 'I7', 'V7'
    ],
    # Mudança rápida no compasso 2
    # Uso: Variação mais dinâmica
}
```

### 2.4 Fórmulas de Compasso

```python
TIME_SIGNATURES = {
    '4/4': {
        'beats_per_bar': 4,
        'note_value': 4,  # Semínima = 1 batida
        'feel': 'common_time',
        'strong_beats': [1, 3],
        'description': 'Tempo comum - mais usado na música ocidental'
    },

    '3/4': {
        'beats_per_bar': 3,
        'note_value': 4,
        'feel': 'waltz',
        'strong_beats': [1],
        'description': 'Valsa - ONE two three, ONE two three'
    },

    '6/8': {
        'beats_per_bar': 6,
        'note_value': 8,
        'feel': 'compound_duple',
        'strong_beats': [1, 4],
        'description': 'Compasso composto - ONE two three FOUR five six'
    },

    '2/4': {
        'beats_per_bar': 2,
        'note_value': 4,
        'feel': 'march',
        'strong_beats': [1],
        'description': 'Marcha - LEFT right, LEFT right'
    },

    '5/4': {
        'beats_per_bar': 5,
        'note_value': 4,
        'feel': 'asymmetric',
        'strong_beats': [1],
        'description': 'Assimétrico - "Take Five" de Dave Brubeck'
    },

    '7/8': {
        'beats_per_bar': 7,
        'note_value': 8,
        'feel': 'balkan',
        'strong_beats': [1, 4],  # ou [1, 3, 5] dependendo
        'description': 'Música balcânica - agrupamento 2+2+3 ou 3+2+2'
    },

    '12/8': {
        'beats_per_bar': 12,
        'note_value': 8,
        'feel': 'shuffle',
        'strong_beats': [1, 4, 7, 10],
        'description': 'Shuffle blues - swing triplet feel'
    }
}
```

### 2.5 Forma Musical

```python
SONG_STRUCTURES = {
    'verse_chorus': {
        'sections': ['Intro', 'Verse1', 'Chorus', 'Verse2', 'Chorus',
                     'Bridge', 'Chorus', 'Outro'],
        'bars': [8, 16, 16, 16, 16, 8, 16, 8],
        'use': 'Pop, rock clássico'
    },

    'pop_modern': {
        'sections': ['Intro', 'Verse1', 'Pre-Chorus', 'Chorus',
                     'Verse2', 'Pre-Chorus', 'Chorus',
                     'Bridge', 'Chorus', 'Chorus', 'Outro'],
        'bars': [4, 8, 8, 16, 8, 8, 16, 8, 16, 16, 4],
        'use': 'Pop moderno (estrutura padrão de hit)'
    },

    'aaba': {
        'sections': ['A', 'A', 'B', 'A'],
        'bars': [8, 8, 8, 8],
        'use': 'Jazz standards, Tin Pan Alley'
    },

    'blues_12bar': {
        'sections': ['12-bar', '12-bar', '12-bar'],
        'bars': [12, 12, 12],
        'use': 'Blues tradicional'
    },

    'edm': {
        'sections': ['Intro', 'Buildup1', 'Drop1', 'Breakdown',
                     'Buildup2', 'Drop2', 'Outro'],
        'bars': [16, 16, 32, 16, 16, 32, 16],
        'use': 'EDM, house, dubstep'
    },

    'aba': {
        'sections': ['A', 'B', 'A'],
        'bars': [16, 16, 16],
        'use': 'Forma ternária clássica'
    }
}
```

#### Características por Seção

```python
SECTION_CHARACTERISTICS = {
    'intro': {
        'energy': 0.3,
        'complexity': 0.2,
        'density': 0.4,
        'purpose': 'Estabelecer tom, groove, atmosfera',
        'typical_elements': ['Riff principal', 'Groove de bateria', 'Pads atmosféricos']
    },

    'verse': {
        'energy': 0.5,
        'complexity': 0.4,
        'density': 0.5,
        'purpose': 'Contar história, desenvolver narrativa',
        'typical_elements': ['Vocal principal', 'Backing simples', 'Menos instrumentos']
    },

    'pre_chorus': {
        'energy': 0.7,
        'complexity': 0.5,
        'density': 0.6,
        'purpose': 'Criar tensão, preparar o clímax',
        'typical_elements': ['Harmonia ascendente', 'Aumento de dinâmica', 'Riser']
    },

    'chorus': {
        'energy': 0.9,
        'complexity': 0.6,
        'density': 0.8,
        'purpose': 'Momento climático, hook principal',
        'typical_elements': ['Full band', 'Hook melódico', 'Backing vocals', 'Bateria completa']
    },

    'bridge': {
        'energy': 0.6,
        'complexity': 0.7,
        'density': 0.6,
        'purpose': 'Contraste, surpresa, novo material',
        'typical_elements': ['Mudança harmônica', 'Nova melodia', 'Contraste dinâmico']
    },

    'breakdown': {
        'energy': 0.3,
        'complexity': 0.3,
        'density': 0.3,
        'purpose': 'Alívio de tensão, preparar buildup',
        'typical_elements': ['Elementos mínimos', 'Filter sweep', 'Vocal chop']
    },

    'buildup': {
        'energy': 0.8,
        'complexity': 0.6,
        'density': 0.7,
        'purpose': 'Criar expectativa para o drop',
        'typical_elements': ['Riser', 'Drum fill', 'Filter open', 'Crescendo']
    },

    'drop': {
        'energy': 1.0,
        'complexity': 0.8,
        'density': 1.0,
        'purpose': 'Release máximo de energia',
        'typical_elements': ['Bass pesado', 'Full drums', 'Lead synth', 'Maximum impact']
    },

    'outro': {
        'energy': 0.3,
        'complexity': 0.3,
        'density': 0.4,
        'purpose': 'Conclusão, fade out',
        'typical_elements': ['Elementos reduzidos', 'Repetição de hook', 'Fade']
    }
}
```

### 2.6 Gêneros Musicais

```python
GENRE_TEMPLATES = {
    'pop': {
        'tempo': (100, 130),
        'time_signature': '4/4',
        'scales': ['major', 'minor_natural'],
        'common_progressions': ['pop_basic', 'pop_classic'],
        'structure': 'pop_modern',
        'vocal_range': ('C3', 'C5'),
        'instruments': ['vocals', 'drums', 'bass', 'guitar', 'synth', 'piano'],
        'production': ['Polished', 'Clean', 'Compressed', 'Radio-ready'],
        'characteristics': {
            'hook_focused': True,
            'repetitive': True,
            'catchy': True,
            'commercial': True
        }
    },

    'rock': {
        'tempo': (110, 140),
        'time_signature': '4/4',
        'scales': ['pentatonic_minor', 'blues', 'minor_natural'],
        'common_progressions': ['I-IV-V', 'I-bVII-IV', 'i-VI-III-VII'],
        'structure': 'verse_chorus',
        'vocal_range': ('E3', 'E5'),
        'instruments': ['vocals', 'electric_guitar', 'bass', 'drums'],
        'production': ['Distorted guitars', 'Loud drums', 'Punchy', 'Raw'],
        'characteristics': {
            'energetic': True,
            'guitar_driven': True,
            'attitude': True
        }
    },

    'jazz': {
        'tempo': (80, 180),
        'time_signature': '4/4',
        'scales': ['dorian', 'mixolydian', 'blues', 'altered'],
        'common_progressions': ['ii_V_I', 'rhythm_changes', 'jazz_turnaround'],
        'structure': 'aaba',
        'vocal_range': ('A2', 'A4'),
        'instruments': ['piano', 'bass', 'drums', 'saxophone', 'trumpet', 'vocals'],
        'production': ['Natural', 'Room ambience', 'Dynamic', 'Live feel'],
        'characteristics': {
            'improvisation': True,
            'complex_harmony': True,
            'swing_feel': True,
            'sophisticated': True
        }
    },

    'edm': {
        'tempo': (120, 140),
        'time_signature': '4/4',
        'scales': ['minor_harmonic', 'phrygian', 'minor_natural'],
        'common_progressions': ['i-VI-III-VII', 'i-bVII-bVI-bVII'],
        'structure': 'edm',
        'vocal_range': ('G3', 'G5'),
        'instruments': ['synth_lead', 'synth_bass', 'drums', 'pad', 'fx'],
        'production': ['Sidechain compression', 'Big reverb', 'Filter automation', 'Loud'],
        'characteristics': {
            'drop_focused': True,
            'buildups': True,
            'electronic': True,
            'danceable': True
        }
    },

    'hip_hop': {
        'tempo': (70, 100),
        'time_signature': '4/4',
        'scales': ['minor_natural', 'blues', 'pentatonic_minor'],
        'common_progressions': ['i-bVII-i', 'i-iv-i'],
        'structure': 'verse_chorus',
        'vocal_range': ('C3', 'C4'),
        'instruments': ['vocals', '808_bass', 'drums', 'samples', 'synth'],
        'production': ['Heavy bass', 'Crisp hi-hats', 'Sampled', 'Hard-hitting'],
        'characteristics': {
            'rhythm_focused': True,
            'lyric_focused': True,
            'sampling': True,
            'swagger': True
        }
    },

    'r_and_b': {
        'tempo': (60, 90),
        'time_signature': '4/4',
        'scales': ['minor_natural', 'dorian', 'blues'],
        'common_progressions': ['ii-V-I', 'I-vi-ii-V'],
        'structure': 'pop_modern',
        'vocal_range': ('G3', 'G5'),
        'instruments': ['vocals', 'bass', 'drums', 'keys', 'guitar'],
        'production': ['Smooth', 'Lush', 'Warm', 'Groovy'],
        'characteristics': {
            'vocal_focused': True,
            'groovy': True,
            'smooth': True,
            'emotional': True
        }
    },

    'country': {
        'tempo': (100, 120),
        'time_signature': '4/4',
        'scales': ['major', 'pentatonic_major', 'mixolydian'],
        'common_progressions': ['I-IV-V', 'I-V-vi-IV'],
        'structure': 'verse_chorus',
        'vocal_range': ('G3', 'G5'),
        'instruments': ['vocals', 'acoustic_guitar', 'steel_guitar', 'fiddle', 'bass', 'drums'],
        'production': ['Natural', 'Bright', 'Twangy', 'Clear vocals'],
        'characteristics': {
            'storytelling': True,
            'twangy': True,
            'traditional': True
        }
    },

    'reggae': {
        'tempo': (80, 110),
        'time_signature': '4/4',
        'scales': ['major', 'minor_natural', 'pentatonic'],
        'common_progressions': ['I-IV-I-V', 'i-bVII-IV'],
        'structure': 'verse_chorus',
        'vocal_range': ('C3', 'C5'),
        'instruments': ['vocals', 'guitar', 'bass', 'drums', 'organ', 'percussion'],
        'production': ['Offbeat guitar', 'Heavy bass', 'Echo/delay', 'Relaxed'],
        'characteristics': {
            'offbeat_rhythm': True,
            'laid_back': True,
            'message_focused': True
        }
    },

    'bossa_nova': {
        'tempo': (90, 110),
        'time_signature': '4/4',
        'scales': ['major', 'dorian'],
        'common_progressions': ['ii-V-I', 'I-vi-ii-V'],
        'structure': 'aaba',
        'vocal_range': ('C3', 'C5'),
        'instruments': ['vocals', 'nylon_guitar', 'bass', 'light_drums', 'piano'],
        'production': ['Intimate', 'Soft', 'Warm', 'Natural'],
        'characteristics': {
            'syncopated': True,
            'sophisticated': True,
            'romantic': True,
            'brazilian': True
        }
    },

    'metal': {
        'tempo': (140, 200),
        'time_signature': '4/4',
        'scales': ['pentatonic_minor', 'phrygian', 'locrian'],
        'common_progressions': ['i-bVII-bVI-bVII', 'i-iv-v'],
        'structure': 'verse_chorus',
        'vocal_range': ('E2', 'E4'),
        'instruments': ['vocals', 'electric_guitar', 'bass', 'drums'],
        'production': ['Heavy distortion', 'Double bass drum', 'Aggressive', 'Loud'],
        'characteristics': {
            'aggressive': True,
            'fast': True,
            'powerful': True,
            'dark': True
        }
    }
}
```

### 2.7 Princípios de Melodia

```python
MELODIC_PRINCIPLES = {
    'contour': {
        'ascending': 'Notas vão subindo - cria expectativa',
        'descending': 'Notas vão descendo - resolve tensão',
        'arch': 'Sobe até o pico e desce - natural e satisfatório',
        'inverted_arch': 'Desce e depois sobe - menos comum',
        'wave': 'Padrão ondulante - movimento contínuo',
        'static': 'Repetição de notas próximas - calmante',
    },

    'motion': {
        'stepwise': 'Movimento por grau (2ª) - fácil de cantar',
        'skip': 'Salto de 3ª - ainda confortável',
        'leap': 'Saltos grandes (>4ª) - expressivo mas difícil',
        'rule': 'Saltos grandes devem resolver por movimento contrário stepwise'
    },

    'range': {
        'vocal_comfortable': '1.5 oitavas máximo',
        'verse': 'Range menor, mais restrito',
        'chorus': 'Range maior, nota mais alta',
        'climax': 'Ponto mais alto da música deve aparecer UMA vez'
    },

    'repetition': {
        'motif': 'Ideia musical curta (2-4 notas) que se repete',
        'sequence': 'Repetir motivo em alturas diferentes',
        'variation': 'Mudar ritmo ou notas do motivo',
        'rule': 'Repetir para coesão, variar para manter interesse'
    },

    'rhythm': {
        'syncopation': 'Acentuar tempos fracos - cria interesse',
        'straight': 'Ritmo regular - previsível',
        'dotted': 'Ritmo pontuado - energético',
        'triplet': 'Tercinas - fluido'
    },

    'tension_release': {
        'tension_notes': 'Notas fora do acorde (2ª, 4ª, 7ª)',
        'release_notes': 'Notas do acorde (1ª, 3ª, 5ª)',
        'rule': 'Criar tensão e resolver para notas estáveis'
    }
}
```

### 2.8 Ritmo e Feel

```python
RHYTHMIC_PATTERNS = {
    'straight_8th': {
        'pattern': [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        'feel': 'Reto, mecânico',
        'use': 'Rock, pop, disco'
    },

    'swing_8th': {
        'pattern': [0.67, 0.33, 0.67, 0.33, 0.67, 0.33, 0.67, 0.33],
        'feel': 'Swing, shuffle',
        'use': 'Jazz, blues, swing'
    },

    'triplet': {
        'pattern': [0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33],
        'feel': 'Ternário, fluido',
        'use': 'Valsa, alguns blues'
    },

    'syncopated': {
        'pattern': [0.5, 0.25, 0.25, 0.5, 0.5],
        'feel': 'Síncope, fora do tempo',
        'use': 'Funk, reggae, jazz'
    },

    'dotted': {
        'pattern': [0.75, 0.25, 0.75, 0.25, 0.75, 0.25],
        'feel': 'Pontuado, saltitante',
        'use': 'Marcha, alguns rocks'
    },

    'latin_clave': {
        'pattern': [1, 0.5, 0.5, 0.5, 0.5],
        'feel': 'Clave latina (3-2 ou 2-3)',
        'use': 'Salsa, rumba, bossa nova'
    }
}
```

---

## 3. Arquitetura de Sistema Multi-Agente

### 3.1 Visão Geral

```
┌─────────────────────────────────────────────────────────────────┐
│              🎼 ORQUESTRADOR PRINCIPAL                          │
│     (Coordena todos os agentes e gerencia o workflow)           │
└──────────────┬──────────────────────────────────────────────────┘
               │
    ┌──────────┴────────┬──────────┬──────────┬──────────┬─────────┐
    │                   │          │          │          │         │
┌───▼────┐   ┌─────────▼──┐   ┌───▼────┐  ┌──▼─────┐  ┌▼────────┐ │
│AGENTE  │   │  AGENTE    │   │AGENTE  │  │AGENTE  │  │ AGENTE  │ │
│TEÓRICO │   │HARMONIZA   │   │MELO    │  │LÍRICO  │  │ CRÍTICO │ │
│MUSICAL │   │    DOR     │   │ DISTA  │  │        │  │         │ │
│        │   │            │   │        │  │        │  │         │ │
│📚      │   │🎹          │   │🎵      │  │✍️      │  │🎯       │ │
└───┬────┘   └─────┬──────┘   └───┬────┘  └───┬────┘  └─┬───────┘ │
    │              │              │           │         │         │
    └──────────────┴──────────────┴───────────┴─────────┘         │
                             │                                    │
                   ┌─────────▼─────────┐                          │
                   │  AGENTE PRODUTOR  │◄─────────────────────────┘
                   │  (Gera prompt     │
                   │   para Suno v5)   │
                   │  🎧               │
                   └─────────┬─────────┘
                             │
                   ┌─────────▼─────────┐
                   │    SUNO V5 API    │
                   │    🎶            │
                   └───────────────────┘
```

### 3.2 Padrão de Comunicação

```python
# Fluxo de dados entre agentes

USER_REQUEST = {
    "text": "Crie uma música alegre sobre verão",
    "genre_hint": "pop tropical",
    "mood": "uplifting",
    "language": "english"
}

# Agente 1: Teórico analisa
THEORY_OUTPUT = {
    "genre": "tropical_house",
    "key": "C_major",
    "tempo": 120,
    "time_signature": "4/4",
    "scales": ["C_major"],
    "structure": [...],
    "mood": {...}
}

# Agente 2: Harmonizador cria progressões
HARMONY_OUTPUT = {
    "verse_progression": ["C", "G/B", "Am", "F"],
    "chorus_progression": ["C", "G", "Am", "F"],
    ...
}

# Agente 3: Melodista compõe melodia
MELODY_OUTPUT = {
    "verse_melody": {...},
    "chorus_hook": {...},
    ...
}

# Agente 4: Lírico escreve letra
LYRICS_OUTPUT = {
    "verse1": "...",
    "chorus": "...",
    ...
}

# Agente 5: Produtor gera prompt
PRODUCER_OUTPUT = {
    "suno_prompt": "...",
    "arrangement": {...}
}

# Agente 6: Crítico avalia
CRITIC_OUTPUT = {
    "score": 8.5,
    "approval": true,
    "suggestions": [...]
}
```

---

## 4. Detalhamento dos Agentes

### 4.1 Agente Teórico Musical (Music Theory Expert)

**Papel:** Analista e Arquiteto Musical

**Responsabilidades:**
1. Interpretar requisição do usuário
2. Identificar gênero apropriado
3. Definir parâmetros musicais fundamentais
4. Garantir coerência teórica

**Knowledge Base:**
```python
THEORY_AGENT_KNOWLEDGE = {
    "scales": SCALES,  # Todas as escalas
    "modes": MODES,    # Modos gregos
    "genres": GENRE_TEMPLATES,  # 50+ gêneros
    "structures": SONG_STRUCTURES,  # Formas musicais
    "time_signatures": TIME_SIGNATURES,
    "tempo_feel_mapping": {
        "calm": (60, 80),
        "moderate": (90, 110),
        "energetic": (120, 140),
        "intense": (150, 180)
    },
    "mood_key_mapping": {
        "happy": ["major", "lydian", "mixolydian"],
        "sad": ["minor", "aeolian", "phrygian"],
        "mysterious": ["phrygian", "locrian"],
        "dreamy": ["lydian", "major7_chords"]
    }
}
```

**Input Esperado:**
```json
{
    "user_request": "Crie uma música alegre sobre verão e amor",
    "genre_hint": "tropical house",
    "mood": "uplifting, energetic",
    "language": "english",
    "duration": "3-4 minutes"
}
```

**Output Gerado:**
```json
{
    "genre": "tropical_house",
    "subgenre": "summer_pop",
    "key": "C_major",
    "tempo": 120,
    "time_signature": "4/4",
    "scales_to_use": ["C_major", "A_minor_pentatonic"],
    "structure": {
        "sections": ["Intro", "Verse1", "Pre-Chorus", "Chorus",
                     "Verse2", "Pre-Chorus", "Chorus",
                     "Bridge", "Chorus", "Outro"],
        "bars_per_section": [8, 16, 8, 16, 16, 8, 16, 8, 16, 8]
    },
    "mood_characteristics": {
        "energy": 0.8,
        "valence": 0.9,
        "danceability": 0.85,
        "emotional_arc": "positive_to_euphoric"
    },
    "production_hints": {
        "instruments": ["synth_pads", "marimba", "tropical_percussion",
                        "deep_bass", "piano_chords"],
        "vocal_style": "bright_female",
        "effects": ["reverb", "delay", "sidechain"]
    }
}
```

**Prompt para o Agente (Claude):**
```
Você é um especialista em teoria musical com conhecimento profundo de
gêneros, escalas, progressões e estruturas musicais.

Analise este pedido do usuário:
"{user_request}"

Baseado nesta knowledge base:
{THEORY_AGENT_KNOWLEDGE}

Defina:
1. Gênero musical mais apropriado
2. Tonalidade (key) e escalas a usar
3. Tempo (BPM) e métrica (time signature)
4. Estrutura da música (seções e compassos)
5. Características de mood (energia, valence, etc)
6. Dicas de produção e instrumentação

Responda em JSON formatado conforme o schema de output.
```

---

### 4.2 Agente Harmonizador (Harmony Architect)

**Papel:** Arquiteto de Progressões Harmônicas

**Responsabilidades:**
1. Criar progressões harmônicas por seção
2. Garantir tensão e resolução apropriadas
3. Sugerir substituições e variações
4. Manter coerência harmônica

**Knowledge Base:**
```python
HARMONY_AGENT_KNOWLEDGE = {
    "chord_progressions": CHORD_PROGRESSIONS,
    "chords": {**TRIADS, **SEVENTH_CHORDS, **SUSPENDED_CHORDS},
    "harmonic_functions": {
        "tonic": ["I", "vi", "iii"],
        "subdominant": ["IV", "ii"],
        "dominant": ["V", "vii°"]
    },
    "substitutions": {
        "I": ["I", "iii", "vi"],
        "IV": ["IV", "ii"],
        "V": ["V", "vii°", "III (in minor)"]
    },
    "tension_resolution": {
        "V": "I",
        "vii°": "I",
        "IV": "I or V",
        "ii": "V"
    }
}
```

**Input Esperado:**
```json
{
    "key": "C_major",
    "genre": "tropical_house",
    "structure": ["Intro", "Verse", "Chorus", ...],
    "mood": {"energy": 0.8, "valence": 0.9}
}
```

**Output Gerado:**
```json
{
    "intro_progression": {
        "chords": ["Cmaj7", "Am7", "Fmaj7", "G"],
        "bars_per_chord": [2, 2, 2, 2],
        "harmonic_rhythm": "2 bars per chord",
        "function": "establish_key"
    },

    "verse_progression": {
        "chords": ["C", "G/B", "Am", "F"],
        "bars_per_chord": [2, 2, 2, 2],
        "harmonic_rhythm": "2 bars per chord",
        "function": "stable_foundation"
    },

    "pre_chorus_progression": {
        "chords": ["Dm7", "G7", "Em7", "Am7"],
        "bars_per_chord": [2, 2, 2, 2],
        "harmonic_rhythm": "building tension",
        "function": "create_anticipation"
    },

    "chorus_progression": {
        "chords": ["C", "G", "Am", "F", "C", "G", "F", "G"],
        "bars_per_chord": [2, 2, 2, 2, 2, 2, 2, 2],
        "harmonic_rhythm": "2 bars per chord",
        "function": "climactic_release"
    },

    "bridge_progression": {
        "chords": ["F", "G", "Em", "Am", "F", "G", "C"],
        "bars_per_chord": [1, 1, 2, 2, 1, 1],
        "harmonic_rhythm": "varied",
        "function": "contrast_and_surprise"
    },

    "bass_notes": {
        "verse": ["C", "B", "A", "F"],
        "chorus": ["C", "G", "A", "F"]
    },

    "voice_leading": {
        "smooth_motion": true,
        "common_tones": ["G note in C-G-Am-F"],
        "description": "Minimal voice movement between chords"
    },

    "tension_points": [
        {"bar": 24, "chord": "G7", "type": "dominant_tension", "resolves_to": "Cmaj7"},
        {"bar": 56, "chord": "F#dim", "type": "passing_diminished", "resolves_to": "G"}
    ]
}
```

---

### 4.3 Agente Melodista (Melody Composer)

**Papel:** Compositor de Melodias Memoráveis

**Responsabilidades:**
1. Criar melodias cantáveis e memoráveis
2. Desenvolver motivos e hooks
3. Garantir range vocal apropriado
4. Criar variações interessantes

**Knowledge Base:**
```python
MELODY_AGENT_KNOWLEDGE = {
    "principles": MELODIC_PRINCIPLES,
    "contours": MELODIC_CONTOURS,
    "vocal_ranges": {
        "soprano": ("C4", "C6"),
        "alto": ("G3", "G5"),
        "tenor": ("C3", "C5"),
        "bass": ("E2", "E4"),
        "pop_female": ("G3", "E5"),
        "pop_male": ("G2", "C4")
    },
    "interval_expressiveness": {
        "2nd": "stepwise, easy",
        "3rd": "skip, pleasant",
        "4th": "stable, strong",
        "5th": "very stable, powerful",
        "6th": "expressive, lyrical",
        "7th": "tense, needs resolution",
        "octave": "dramatic, climactic"
    }
}
```

**Input Esperado:**
```json
{
    "key": "C_major",
    "scale": ["C", "D", "E", "F", "G", "A", "B"],
    "chord_progression": ["C", "G", "Am", "F"],
    "section": "chorus",
    "mood": "uplifting"
}
```

**Output Gerado:**
```json
{
    "verse_melody": {
        "motif": "C4-E4-G4 (C major arpeggio)",
        "contour": "ascending_then_static",
        "range": ["C4", "A4"],
        "rhythm": "syncopated_8th_notes",
        "notes_sequence": [
            {"bar": 1, "beat": 1, "pitch": "C4", "duration": 0.5, "syllable": "Sun"},
            {"bar": 1, "beat": 1.5, "pitch": "E4", "duration": 0.5, "syllable": "light"},
            {"bar": 1, "beat": 2, "pitch": "G4", "duration": 1.0, "syllable": "dan"},
            {"bar": 1, "beat": 3, "pitch": "F4", "duration": 0.5, "syllable": "cing"},
            {"bar": 1, "beat": 3.5, "pitch": "E4", "duration": 0.5, "syllable": "on"},
            {"bar": 1, "beat": 4, "pitch": "D4", "duration": 1.0, "syllable": "your"},
            {"bar": 2, "beat": 1, "pitch": "C4", "duration": 2.0, "syllable": "skin"}
        ],
        "characteristics": {
            "stepwise_motion_percent": 0.7,
            "leap_resolution": "all_leaps_resolved",
            "singability": 0.9
        }
    },

    "chorus_hook": {
        "motif": "G4-A4-C5 (leap + step)",
        "contour": "arch",
        "range": ["E4", "C5"],
        "climax_note": "C5",
        "climax_bar": 40,
        "rhythm": "straight_quarter_notes",
        "notes_sequence": [
            {"bar": 33, "beat": 1, "pitch": "E4", "duration": 1.0, "syllable": "This"},
            {"bar": 33, "beat": 2, "pitch": "G4", "duration": 1.0, "syllable": "is"},
            {"bar": 33, "beat": 3, "pitch": "A4", "duration": 1.0, "syllable": "our"},
            {"bar": 33, "beat": 4, "pitch": "C5", "duration": 2.0, "syllable": "sum-"},
            {"bar": 34, "beat": 2, "pitch": "A4", "duration": 1.0, "syllable": "mer"},
            {"bar": 34, "beat": 3, "pitch": "G4", "duration": 2.0, "syllable": "love"}
        ],
        "repetition_count": 3,
        "catchiness_score": 0.92,
        "memorability_factors": [
            "Strong upward leap to climax",
            "Repetitive rhythm",
            "Simple interval pattern",
            "High note on key word 'summer'"
        ]
    },

    "bridge_melody": {
        "motif": "contrasting_to_verse_and_chorus",
        "contour": "descending",
        "range": ["F4", "C5"],
        "rhythm": "legato_half_notes",
        "purpose": "provide_contrast",
        "notes_sequence": [...]
    },

    "melodic_techniques_used": [
        "Repetition with variation",
        "Sequence (transposed motif)",
        "Strong climax at 75% point",
        "Stepwise motion predominant (70%)",
        "Leap resolution by contrary motion",
        "Hook uses memorable interval (perfect 4th)"
    ]
}
```

---

### 4.4 Agente Lírico (Lyric Writer)

**Papel:** Escritor de Letras e Storyteller

**Responsabilidades:**
1. Criar letras coerentes e poéticas
2. Garantir métrica adequada à melodia
3. Desenvolver esquemas de rima
4. Construir narrativa emocional

**Knowledge Base:**
```python
LYRIC_AGENT_KNOWLEDGE = {
    "rhyme_schemes": {
        "AABB": "couplets",
        "ABAB": "alternate",
        "ABCB": "simple alternate",
        "AAAA": "monorhyme",
        "ABBA": "enclosed"
    },
    "syllable_stress": {
        "iambic": "unstressed-STRESSED",
        "trochaic": "STRESSED-unstressed",
        "anapestic": "unstressed-unstressed-STRESSED",
        "dactylic": "STRESSED-unstressed-unstressed"
    },
    "imagery_types": [
        "visual", "auditory", "tactile",
        "olfactory", "gustatory", "kinesthetic"
    ],
    "narrative_arcs": {
        "linear": "beginning → middle → end",
        "circular": "end returns to beginning",
        "fragmented": "non-linear storytelling"
    },
    "genre_vocabulary": {
        "pop": ["love", "heart", "night", "feel", "tonight"],
        "rock": ["fire", "break", "run", "wild", "free"],
        "country": ["truck", "road", "small town", "whiskey", "home"]
    }
}
```

**Input Esperado:**
```json
{
    "theme": "summer romance",
    "mood": "uplifting",
    "genre": "tropical_house",
    "melody_rhythm": {...},
    "syllables_per_line": [8, 8, 8, 8]
}
```

**Output Gerado:**
```json
{
    "song_title": "Our Summer Love",

    "theme_development": {
        "main_theme": "summer_romance",
        "sub_themes": ["freedom", "joy", "memories"],
        "narrative_arc": "present_moment → reflection → eternal_memory"
    },

    "verse1": {
        "lyrics": [
            "Sunlight dancing on your skin",
            "Golden waves are pulling us in",
            "Every moment feels so right",
            "Summer days turn into nights"
        ],
        "rhyme_scheme": "ABAB",
        "syllables_per_line": [8, 8, 8, 8],
        "stressed_pattern": "iambic tetrameter",
        "imagery": {
            "visual": ["sunlight", "golden waves"],
            "tactile": ["skin", "pulling"],
            "temporal": ["days", "nights"]
        },
        "emotional_tone": "present_tense_joy"
    },

    "pre_chorus": {
        "lyrics": [
            "Feel the rhythm in the air",
            "(Whoah-oh-oh)",
            "Nothing else can compare",
            "(Whoah-oh-oh)"
        ],
        "rhyme_scheme": "AABB",
        "function": "build_anticipation",
        "ad_libs": ["Whoah-oh-oh"],
        "emotional_tone": "building_excitement"
    },

    "chorus": {
        "lyrics": [
            "This is our summer love",
            "Bright as the stars above",
            "Hearts beating as one",
            "Dancing until the sun",
            "Our summer love!"
        ],
        "rhyme_scheme": "AABBA",
        "syllables_per_line": [6, 6, 5, 6, 4],
        "hook_phrase": "our summer love",
        "hook_repetitions": 3,
        "imagery": {
            "visual": ["bright", "stars", "sun"],
            "auditory": ["beating"],
            "kinesthetic": ["dancing"]
        },
        "emotional_tone": "euphoric_climax",
        "memorability_factors": [
            "Simple vocabulary",
            "Strong imagery",
            "Repetitive hook",
            "Universal theme"
        ]
    },

    "verse2": {
        "lyrics": [
            "Barefoot running on the sand",
            "You're reaching out to take my hand",
            "Every kiss a sweet surprise",
            "Reflecting in your ocean eyes"
        ],
        "rhyme_scheme": "ABAB",
        "development": "deepens_emotional_connection",
        "imagery_advancement": "more_intimate_than_verse1"
    },

    "bridge": {
        "lyrics": [
            "When the summer fades away",
            "(fades away)",
            "We'll remember every day",
            "(every day)",
            "This feeling never dies",
            "In our hearts it will survive"
        ],
        "rhyme_scheme": "AABBCC",
        "function": "shift_to_reflection",
        "emotional_tone": "bittersweet_but_hopeful",
        "narrative_shift": "present → future_memory"
    },

    "vocabulary_analysis": {
        "reading_level": "8th_grade",
        "positive_word_ratio": 0.85,
        "abstract_vs_concrete": 0.3,
        "imagery_density": 0.78,
        "unique_words": 67,
        "word_repetition": {
            "love": 5,
            "summer": 4,
            "our": 3
        }
    },

    "prosody_match": {
        "syllable_melody_match": 0.95,
        "stress_pattern_alignment": 0.90,
        "natural_speech_rhythm": 0.88
    }
}
```

---

### 4.5 Agente Produtor (Music Producer / Arranger)

**Papel:** Produtor Musical e Gerador de Prompts Suno

**Responsabilidades:**
1. Definir instrumentação e arranjo
2. Criar dinâmica por seção
3. Especificar efeitos e produção
4. **Gerar prompt otimizado para Suno v5**

**Knowledge Base:**
```python
PRODUCER_AGENT_KNOWLEDGE = {
    "instruments_by_genre": GENRE_TEMPLATES,
    "arrangement_techniques": {
        "layering": "Add instruments progressively",
        "dynamics": "Soft to loud transitions",
        "space": "Use silence effectively",
        "contrast": "Vary texture between sections"
    },
    "suno_prompting_best_practices": {
        "structure": "[Tags] → [Markers] → Lyrics → (Directions)",
        "effective_tags": ["Genre", "Mood", "Vocal", "Production"],
        "section_markers": ["[Intro]", "[Verse]", "[Chorus]", etc],
        "production_hints": "(Rising synth)", "(Bass drop)", etc
    }
}
```

**Output Gerado:**
```json
{
    "arrangement": {
        "intro": {
            "bars": 8,
            "instruments": ["Synth pad (Cmaj7)", "Marimba (melody)", "Light percussion"],
            "dynamics": "pp → mf",
            "production": "Reverb on pad, filter open on marimba",
            "purpose": "Set tropical atmosphere"
        },

        "verse": {
            "bars": 16,
            "instruments": ["Vocals (main)", "Piano stabs (2&4)", "Filtered bass", "Light kick"],
            "dynamics": "mf",
            "production": "Vocal upfront, intimate mix",
            "purpose": "Establish melody and story"
        },

        "pre_chorus": {
            "bars": 8,
            "instruments": ["Vocals", "Building synth riser", "Snare rolls", "Bass increases"],
            "dynamics": "mf → f",
            "production": "Add tension with riser, increase energy",
            "purpose": "Build anticipation"
        },

        "chorus": {
            "bars": 16,
            "instruments": [
                "Vocals (lead + harmony)",
                "Full synth pads",
                "Deep bass (drop)",
                "4-on-floor kick",
                "Marimba pattern",
                "Shakers/percussion"
            ],
            "dynamics": "f",
            "production": "Sidechain compression on synths, big reverb, wide stereo",
            "purpose": "Maximum energy and catchiness"
        },

        "bridge": {
            "bars": 8,
            "instruments": ["Vocals (solo)", "Synth pad (minimal)", "Distant percussion"],
            "dynamics": "mp",
            "production": "Remove drums, intimate space, prepare for final chorus",
            "purpose": "Contrast and emotional moment"
        },

        "final_chorus": {
            "bars": 16,
            "instruments": ["All elements + vocal ad-libs", "Extra synth layer"],
            "dynamics": "ff",
            "production": "Maximum density, climax of song",
            "purpose": "Euphoric finale"
        }
    },

    "suno_v5_prompt": "...",  # Ver seção 6 para detalhes

    "production_notes": {
        "key_effects": [
            "Sidechain compression on synths (ducking to kick)",
            "Reverb: Large hall on vocals, medium on synths",
            "Delay: 1/4 note on vocal ad-libs",
            "Filter automation: Open during buildups"
        ],
        "mix_notes": [
            "Vocals: Center, upfront, -3dB headroom",
            "Bass: Center, mono below 100Hz",
            "Synths: Wide stereo, sidechained",
            "Percussion: Panned for width"
        ]
    }
}
```

---

### 4.6 Agente Crítico Musical (Quality Evaluator)

**Papel:** Avaliador de Qualidade e Curador

**Responsabilidades:**
1. Avaliar todas as propostas dos agentes
2. Identificar problemas e inconsistências
3. Sugerir melhorias específicas
4. Aprovar ou rejeitar para iteração

**Knowledge Base:**
```python
CRITIC_AGENT_KNOWLEDGE = {
    "evaluation_criteria": {
        "melody": ["catchiness", "singability", "originality", "memorability"],
        "harmony": ["coherence", "voice_leading", "genre_appropriateness"],
        "lyrics": ["imagery", "rhyme_quality", "meaning", "prosody"],
        "production": ["arrangement", "genre_authenticity", "dynamics"]
    },
    "common_mistakes": [
        "Clichéd progressions",
        "Boring melody (static contour)",
        "Forced rhymes",
        "Inconsistent genre elements",
        "Poor prosody (syllables don't match melody)"
    ],
    "hit_song_principles": [
        "Strong hook (repeated 3+ times)",
        "Clear structure",
        "Emotional arc",
        "Memorable title",
        "Universal theme"
    ]
}
```

**Output Gerado:**
```json
{
    "overall_score": 8.5,

    "detailed_scores": {
        "melody_catchiness": 9.0,
        "harmonic_coherence": 8.5,
        "lyric_quality": 8.0,
        "production_suitability": 9.0,
        "genre_authenticity": 8.5,
        "originality": 7.5,
        "commercial_potential": 8.0
    },

    "strengths": [
        "✅ Hook melódico muito forte no refrão (C5 no climax)",
        "✅ Progressão I-V-vi-IV é efetiva e testada",
        "✅ Letra tem imagens vívidas e tema universal",
        "✅ Estrutura pop moderna bem executada",
        "✅ Produção apropriada ao gênero tropical house",
        "✅ Buildup pré-refrão cria boa tensão"
    ],

    "weaknesses": [
        "⚠️ Verso 2 melodicamente muito similar ao verso 1",
        "⚠️ Bridge é curta (4 compassos) - poderia ser 8",
        "⚠️ Progressão é muito comum (I-V-vi-IV overused)",
        "⚠️ Falta um elemento surpresa ou twist"
    ],

    "specific_issues": [
        {
            "location": "Verse 2, bars 17-24",
            "issue": "Melodia idêntica ao Verso 1",
            "severity": "medium",
            "suggestion": "Adicionar variação: octave jump ou ornamentação rítmica"
        },
        {
            "location": "Bridge, bars 57-60",
            "issue": "Muito curto para criar contraste efetivo",
            "severity": "medium",
            "suggestion": "Estender para 8 compassos, adicionar nova ideia melódica"
        }
    ],

    "suggestions": [
        "🎵 MELODIA: No verso 2, adicionar octave jump na palavra 'surprise' para criar variação",
        "🎵 HARMONIA: Considerar usar Fmaj7 ao invés de F no bridge para diferenciação",
        "🎵 LETRA: Palavra 'surprise' na linha 3 do verso 2 quebra um pouco o flow - considerar alternativa",
        "🎧 PRODUÇÃO: Adicionar um post-chorus instrumental hook de 4 bars após o refrão final",
        "🎯 ESTRUTURA: Estender bridge de 4 para 8 compassos"
    ],

    "comparison_to_references": {
        "similar_songs": [
            "Kygo - Firestone (tropical house reference)",
            "Clean Bandit - Rather Be (pop structure)"
        ],
        "how_it_compares": "Estrutura similar mas precisa de mais elementos únicos para se destacar"
    },

    "approval_decision": {
        "status": "APPROVED_WITH_SUGGESTIONS",
        "ready_for_suno": true,
        "confidence": 0.85,
        "reasoning": "Composição sólida com boa fundação. Sugestões melhorariam mas não são críticas. Aprovado para geração com possibilidade de iteração posterior."
    },

    "iteration_recommendations": {
        "priority_1": "Variar melodia do verso 2",
        "priority_2": "Estender bridge para 8 bars",
        "priority_3": "Adicionar elemento único/surpresa"
    }
}
```

---

## 5. Implementação Técnica

### 5.1 Stack Tecnológico

```python
TECHNOLOGY_STACK = {
    "orchestration_framework": [
        "LangChain",      # Recomendado: Flexível, bem documentado
        "CrewAI",         # Alternativa: Focado em multi-agent
        "AutoGen",        # Alternativa: Microsoft, bom para conversação
        "Custom Python"   # Se quiser controle total
    ],

    "llm_provider": {
        "recommended": "Anthropic Claude 3.5 Sonnet",
        "reasoning": "Melhor para raciocínio musical complexo",
        "alternatives": ["GPT-4", "GPT-4-Turbo", "Mixtral"]
    },

    "vector_database": {
        "for": "Armazenar knowledge base musical",
        "options": ["Pinecone", "ChromaDB", "Weaviate", "FAISS"]
    },

    "music_theory_libs": {
        "music21": "Análise e teoria musical em Python",
        "mingus": "Teoria musical, composição",
        "pretty_midi": "Manipulação MIDI (já usado)",
        "librosa": "Análise de áudio (opcional)"
    },

    "api_integration": {
        "suno_api": "API v5 para geração",
        "note": "Verificar documentação oficial da Suno"
    },

    "development": {
        "language": "Python 3.9+",
        "type_hints": "Usar typing para robustez",
        "testing": "pytest para testes unitários",
        "logging": "structlog para logs estruturados"
    }
}
```

### 5.2 Estrutura do Projeto

```
songcomposer-ai-agents/
├── src/
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py          # Classe base para todos os agentes
│   │   ├── theory_agent.py        # Agente 1: Teórico
│   │   ├── harmony_agent.py       # Agente 2: Harmonizador
│   │   ├── melody_agent.py        # Agente 3: Melodista
│   │   ├── lyric_agent.py         # Agente 4: Lírico
│   │   ├── producer_agent.py      # Agente 5: Produtor
│   │   └── critic_agent.py        # Agente 6: Crítico
│   │
│   ├── knowledge/
│   │   ├── __init__.py
│   │   ├── scales.py              # SCALES, MODES
│   │   ├── chords.py              # CHORDS, PROGRESSIONS
│   │   ├── genres.py              # GENRE_TEMPLATES
│   │   ├── structures.py          # SONG_STRUCTURES
│   │   └── principles.py          # MELODIC_PRINCIPLES, etc
│   │
│   ├── orchestrator/
│   │   ├── __init__.py
│   │   ├── orchestrator.py        # Coordenador principal
│   │   └── workflow.py            # Definição de workflow
│   │
│   ├── integrations/
│   │   ├── __init__.py
│   │   ├── suno_client.py         # Cliente Suno API
│   │   └── midi_utils.py          # Utilidades MIDI
│   │
│   ├── prompts/
│   │   ├── __init__.py
│   │   ├── theory_prompts.py
│   │   ├── harmony_prompts.py
│   │   └── ...                     # Prompts para cada agente
│   │
│   └── schemas/
│       ├── __init__.py
│       ├── requests.py             # Schemas de input
│       └── responses.py            # Schemas de output
│
├── tests/
│   ├── test_agents/
│   ├── test_knowledge/
│   └── test_orchestrator/
│
├── examples/
│   ├── simple_song.py
│   ├── genre_exploration.py
│   └── interactive_composer.py
│
├── docs/
│   ├── MUSIC_THEORY.md             # Este documento
│   ├── API_REFERENCE.md
│   ├── AGENT_GUIDE.md
│   └── EXAMPLES.md
│
├── pyproject.toml
├── requirements.txt
├── README.md
└── .env.example
```

### 5.3 Código Base - Implementação

Ver arquivo `IMPLEMENTATION.py` separado para código completo.

**Exemplo de Agente Base:**

```python
from abc import ABC, abstractmethod
from typing import Dict, Any
from anthropic import Anthropic

class BaseAgent(ABC):
    """Classe base para todos os agentes musicais"""

    def __init__(self, model: str = "claude-3-5-sonnet-20241022"):
        self.client = Anthropic()
        self.model = model
        self.knowledge_base = self._load_knowledge()

    @abstractmethod
    def _load_knowledge(self) -> Dict[str, Any]:
        """Carrega knowledge base específica do agente"""
        pass

    @abstractmethod
    def _build_prompt(self, input_data: Dict) -> str:
        """Constrói prompt específico do agente"""
        pass

    @abstractmethod
    def process(self, input_data: Dict) -> Dict:
        """Processa input e retorna output"""
        pass

    def _call_llm(self, prompt: str) -> str:
        """Chama o LLM com o prompt"""
        message = self.client.messages.create(
            model=self.model,
            max_tokens=4000,
            messages=[{"role": "user", "content": prompt}]
        )
        return message.content[0].text
```

---

## 6. Integração com Suno v5

### 6.1 Melhores Práticas de Prompting

```python
SUNO_V5_BEST_PRACTICES = {
    "prompt_structure": """
    [Genre Tags][Mood Tags]
    [Vocal Description]
    [BPM, Time Signature, Key]

    [Section Marker - Production Notes]
    Lyrics here
    (Instrumental/vocal directions)

    Repeat for each section
    """,

    "effective_genre_tags": {
        "be_specific": "[Tropical House] > [House] > [Electronic]",
        "layer_tags": "[Tropical House][Summer Pop][Uplifting]",
        "max_tags": "3-5 tags para melhores resultados",
        "avoid_conflicting": "Não misturar [Dark] com [Uplifting]"
    },

    "vocal_descriptions": {
        "gender": "[Male Vocals]", "[Female Vocals]", "[Mixed Vocals]",
        "style": "[Bright]", "[Raspy]", "[Smooth]", "[Powerful]",
        "technique": "[Falsetto]", "[Belting]", "[Whispered]",
        "emotion": "[Emotional]", "[Energetic]", "[Melancholic]",
        "example": "[Bright Female Vocals, Emotional, Catchy]"
    },

    "section_markers": {
        "basic": ["[Intro]", "[Verse]", "[Chorus]", "[Outro]"],
        "advanced": ["[Pre-Chorus]", "[Bridge]", "[Hook]",
                     "[Breakdown]", "[Build]", "[Drop]"],
        "numbered": ["[Verse 1]", "[Verse 2]", "[Chorus 1]"],
        "instrumental": ["[Instrumental]", "[Solo]", "[Interlude]"]
    },

    "production_hints": {
        "dynamics": ["(Rising)", "(Building)", "(Fade out)", "(Crescendo)"],
        "instruments": ["(Synth lead)", "(808 bass)", "(Piano chords)", "(Guitar solo)"],
        "effects": ["(Reverb)", "(Echo)", "(Filter sweep)", "(Vocal chop)"],
        "arrangement": ["(Drums drop)", "(Bass drop)", "(Full band)", "(Minimal)"]
    },

    "vocal_directions": {
        "delivery": ["(Whispered)", "(Shouted)", "(Spoken)", "(Sung)"],
        "harmonies": ["(Harmonies)", "(Doubled)", "(Layered vocals)"],
        "ad_libs": ["(Oh-oh-oh)", "(Yeah-yeah)", "(Ah-ah-ah)"],
        "effects": ["(Vocoder)", "(Auto-tune)", "(Distorted)"]
    }
}
```

### 6.2 Template de Prompt Suno v5

```
[{genre}][{subgenre}][{mood}]
[{vocal_type}, {vocal_characteristics}]
[{bpm} BPM, {time_sig}, {key}]

[Intro - {production_notes}]
({instrumental_description})

[Verse 1 - {production_notes}]
{verse1_lyrics}
({vocal_directions})

[Pre-Chorus - {production_notes}]
{prechorus_lyrics}
({vocal_directions})

[Chorus - {production_notes}]
{chorus_lyrics}
({backing_vocals})

[Verse 2 - {production_notes}]
{verse2_lyrics}

[Pre-Chorus]
{prechorus_lyrics}

[Chorus]
{chorus_lyrics}

[Bridge - {production_notes}]
{bridge_lyrics}
({vocal_directions})

[Final Chorus - {production_notes}]
{chorus_lyrics}
({extra_energy_notes})

[Outro - {production_notes}]
({outro_notes})
```

### 6.3 Exemplo Completo de Prompt Suno v5

```
[Tropical House][Summer Pop][Uplifting Electronic]
[Bright Female Vocals, Catchy, Emotional]
[120 BPM, 4/4, C Major]

[Intro - Synth Pads, Marimba, Building]
(Warm synth pad on Cmaj7, marimba playing tropical melody, light percussion entering at bar 4)

[Verse 1 - Laid-back, Piano Chords, Intimate]
Sunlight dancing on your skin
Golden waves are pulling us in
Every moment feels so right
Summer days turn into nights
(Piano stabs on beats 2 and 4, filtered bass, soft kick, vocal upfront and clear)

[Pre-Chorus - Rising Energy, Adding Layers, Tension Build]
Feel the rhythm in the air
(Whoah-oh-oh)
Nothing else can compare
(Whoah-oh-oh)
(Add synth riser, snare rolls building, bass getting stronger)

[Chorus - Drop, Deep Bass, Full Instrumentation, Maximum Energy]
This is our summer love
Bright as the stars above
Hearts beating as one
Dancing until the sun
Our summer love!
(Full bass drop on beat 1, 4-on-floor kick, layered synths, background vocals "ah-ah-ah", sidechain compression)

[Verse 2 - Similar to V1, Add More Percussion]
Barefoot running on the sand
You're reaching out to take my hand
Every kiss a sweet surprise
Reflecting in your ocean eyes
(Add shakers and tropical percussion, keep intimate vocal)

[Pre-Chorus - Building Again]
Feel the rhythm in the air
(Whoah-oh-oh)
Nothing else can compare
(Whoah-oh-oh)
(Longer riser, bigger buildup than first pre-chorus)

[Chorus - Full Energy, Add Extra Layer]
This is our summer love
Bright as the stars above
Hearts beating as one
Dancing until the sun
Our summer love!
(Add extra synth layer, more backing vocals)

[Bridge - Breakdown, Intimate, Pads Only, Emotional Moment]
When the summer fades away
(fades away)
We'll remember every day
(every day)
This feeling never dies
In our hearts it will survive
(Remove drums completely, just warm pad and intimate vocal, reverb on vocal echoes, prepare for final chorus)

[Final Chorus - Climax, Maximum Energy, All Elements]
This is our summer love!
(our summer love!)
Bright as the stars above!
Hearts beating as one!
Dancing until the sun!
This is our summer love!
(Everything at maximum, vocal ad-libs "yeah-yeah-yeah", extra synth stabs, biggest energy of the song)

[Outro - Fade with Marimba and Pads, Nostalgic]
(Our summer love...)
(Our summer love...)
(Marimba melody returns, pads fade out slowly, vocals fade with reverb trail)
```

### 6.4 Integração via API (Exemplo)

```python
import requests
from typing import Dict

class SunoV5Client:
    """Cliente para Suno v5 API"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.suno.ai/v5"  # URL hipotética
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

    def generate_song(
        self,
        prompt: str,
        title: str = None,
        make_instrumental: bool = False,
        model: str = "v5-default"
    ) -> Dict:
        """
        Gera música usando Suno v5

        Args:
            prompt: Prompt completo formatado
            title: Título da música
            make_instrumental: Se True, gera versão instrumental
            model: Modelo Suno a usar

        Returns:
            Dict com resultado da API
        """

        payload = {
            "prompt": prompt,
            "title": title,
            "make_instrumental": make_instrumental,
            "model": model
        }

        response = requests.post(
            f"{self.base_url}/generate",
            headers=self.headers,
            json=payload
        )

        response.raise_for_status()
        return response.json()

    def get_song_status(self, generation_id: str) -> Dict:
        """Checa status de geração"""
        response = requests.get(
            f"{self.base_url}/status/{generation_id}",
            headers=self.headers
        )
        response.raise_for_status()
        return response.json()

    def download_song(self, generation_id: str, output_path: str):
        """Baixa música gerada"""
        response = requests.get(
            f"{self.base_url}/download/{generation_id}",
            headers=self.headers,
            stream=True
        )

        response.raise_for_status()

        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
```

---

## 7. Exemplos Práticos

### 7.1 Exemplo Completo: Workflow de Geração

```python
from orchestrator import MusicOrchestrator

# Inicializar sistema
orchestrator = MusicOrchestrator(
    anthropic_api_key="your_key",
    suno_api_key="your_suno_key"
)

# Requisição do usuário
user_request = {
    "text": "Crie uma música alegre sobre verão e amor na praia",
    "genre_hint": "tropical house",
    "mood": "uplifting, energetic",
    "language": "english",
    "duration": "3-4 minutes"
}

# Executar pipeline completo
result = orchestrator.compose(
    user_request=user_request,
    max_iterations=3,  # Número máximo de iterações se crítico rejeitar
    auto_generate=True  # Se True, envia automaticamente para Suno
)

# Resultado
print(f"✅ Composição concluída!")
print(f"📊 Nota do crítico: {result['critic_score']}/10")
print(f"🎵 Título: {result['title']}")
print(f"🎼 Gênero: {result['genre']}")
print(f"📝 Prompt Suno gerado")

if result['suno_generated']:
    print(f"🎶 Música gerada: {result['suno_audio_url']}")
    print(f"💾 Baixado em: {result['output_path']}")
```

### 7.2 Exemplo: Uso Individual de Agentes

```python
from agents import TheoryAgent, HarmonyAgent, MelodyAgent

# Usar apenas o agente teórico
theory = TheoryAgent()
analysis = theory.analyze_request(
    "Crie uma balada triste de piano"
)
print(analysis)
# Output: {'genre': 'piano_ballad', 'key': 'A_minor', ...}

# Usar apenas o harmonizador
harmony = HarmonyAgent()
chords = harmony.create_progression(
    key="A_minor",
    genre="piano_ballad",
    sections=["Verse", "Chorus"]
)
print(chords)
# Output: {'verse_progression': ['Am', 'F', 'C', 'G'], ...}

# Usar apenas o melodista
melody = MelodyAgent()
tune = melody.compose_melody(
    key="A_minor",
    scale=["A", "B", "C", "D", "E", "F", "G"],
    chord_progression=["Am", "F", "C", "G"],
    section="verse"
)
print(tune)
# Output: {'notes_sequence': [...], 'contour': 'descending', ...}
```

### 7.3 Exemplo: Exploração de Gêneros

```python
# Gerar múltiplas versões da mesma música em gêneros diferentes
genres_to_try = ["pop", "rock", "jazz", "edm", "bossa_nova"]

for genre in genres_to_try:
    result = orchestrator.compose(
        user_request={
            "text": "Música sobre liberdade",
            "genre_hint": genre,
            "mood": "empowering"
        },
        output_dir=f"output/{genre}/"
    )
    print(f"✅ Versão {genre} gerada: {result['output_path']}")
```

---

## 8. Referências e Recursos

### 8.1 Teoria Musical

**Livros:**
- "The Complete Musician" - Steven Laitz
- "Harmonia" - Arnold Schoenberg
- "Techniques of the Contemporary Composer" - David Cope
- "Music Theory Remixed" - Kevin Holm-Hudson

**Online:**
- [musictheory.net](https://www.musictheory.net) - Tutorial interativo
- [teoria.com](https://www.teoria.com) - Exercícios de teoria
- [hooktheory.com](https://www.hooktheory.com) - Análise de progressões de hits

### 8.2 Composição e Songwriting

**Livros:**
- "Writing Better Lyrics" - Pat Pattison
- "The Songwriters Idea Book" - Sheila Davis
- "Making Music: 74 Creative Strategies" - Dennis DeSantis
- "Song Maps: A New System to Write Your Best Lyrics" - Simon Hawkins

**Recursos:**
- [ASCAP Songwriting Resources](https://www.ascap.com)
- [Berklee Online](https://online.berklee.edu)

### 8.3 Produção Musical

**Software:**
- Ableton Live
- FL Studio
- Logic Pro
- Pro Tools

**Conhecimento:**
- [Sound on Sound](https://www.soundonsound.com) - Técnicas de produção
- [MixingSecrets](https://cambridge-mt.com/ms/) - Mixing gratuito

### 8.4 AI Music Tools

**Frameworks:**
- [Magenta](https://magenta.tensorflow.org) - Google AI Music
- [MuseNet](https://openai.com/research/musenet) - OpenAI
- [Jukebox](https://openai.com/research/jukebox) - OpenAI
- [MusicLM](https://google-research.github.io/seanet/musiclm/) - Google

**Libraries:**
- [music21](http://web.mit.edu/music21/) - Análise musical em Python
- [pretty_midi](https://craffel.github.io/pretty-midi/) - Manipulação MIDI
- [librosa](https://librosa.org/) - Análise de áudio
- [mingus](https://github.com/bspaans/python-mingus) - Composição musical

### 8.5 Papers Acadêmicos Relevantes

1. **"SongComposer: A Large Language Model for Lyric and Melody Composition in Song Generation"** (Este projeto)

2. **"MusicLM: Generating Music From Text"** - Google Research, 2023

3. **"Jukebox: A Generative Model for Music"** - OpenAI, 2020

4. **"Music Transformer"** - Huang et al., 2018

5. **"MuseNet"** - OpenAI, 2019

### 8.6 Datasets Musicais

- **Lakh MIDI Dataset** - 176,581 arquivos MIDI
- **Million Song Dataset** - Metadados de 1M músicas
- **FMA (Free Music Archive)** - 106,574 faixas
- **MAESTRO** - Dataset de piano clássico

---

## Apêndice A: Glossário Musical

### Termos Fundamentais

**Acorde** - Combinação de 3+ notas tocadas simultaneamente

**Arpejo** - Notas de um acorde tocadas sequencialmente

**BPM** - Beats Por Minuto, medida de tempo

**Cadência** - Sequência harmônica que conclui uma frase musical

**Clímax** - Ponto de máxima tensão/energia em uma música

**Compasso** - Unidade de tempo na música (ex: 4/4)

**Contraponto** - Técnica de combinar melodias independentes

**Dinâmica** - Variação de volume (pp, p, mf, f, ff)

**Forma** - Estrutura geral da música (AABA, verso-refrão, etc)

**Harmonia** - Estudo dos acordes e suas relações

**Hook** - Elemento musical memorável e cativante

**Intervalo** - Distância entre duas notas

**Modulação** - Mudança de tonalidade

**Motivo** - Ideia musical curta que se repete

**Oitava** - Intervalo de 12 semitons (mesma nota, altura diferente)

**Progressão** - Sequência de acordes

**Resolução** - Movimento de tensão para estabilidade

**Síncope** - Acentuação de tempos fracos

**Tessitura** - Range vocal confortável

**Tonalidade** - Sistema harmônico baseado em uma tônica

**Voz** - Linha melódica individual em arranjo

---

## Apêndice B: Cheatsheet de Progressões

### Top 10 Progressões Mais Usadas

1. **I - V - vi - IV** (Pop magic)
   - C - G - Am - F
   - Exemplos: "Let It Be", "Someone Like You", "Don't Stop Believin'"

2. **I - vi - IV - V** (Doo-wop)
   - C - Am - F - G
   - Exemplos: "Stand By Me", "Blue Moon"

3. **I - IV - V** (Rock clássico)
   - C - F - G
   - Exemplos: "La Bamba", "Twist and Shout"

4. **ii - V - I** (Jazz)
   - Dm7 - G7 - Cmaj7
   - Base do jazz standard

5. **I - bVII - IV** (Rock moderno)
   - C - Bb - F
   - Exemplos: "Sweet Child O' Mine"

6. **i - bVII - bVI - bVII** (Andalusian)
   - Am - G - F - E
   - Flamenco, rock latino

7. **I - V - vi - iii - IV - I - IV - V** (Pachelbel)
   - C - G - Am - Em - F - C - F - G
   - Canon em D

8. **I - I - I - I - IV - IV - I - I - V - IV - I - V** (Blues)
   - 12-bar blues padrão

9. **IV - V - iii - vi** (Royal Road)
   - F - G - Em - Am
   - J-pop, anime

10. **i - VI - III - VII** (EDM menor)
    - Am - F - C - G
    - House, EDM, pop moderno

---

## Apêndice C: Tabela de BPM por Gênero

| Gênero | BPM Típico | Feel |
|--------|-----------|------|
| Ballad | 60-80 | Lento, emotivo |
| Hip-Hop | 70-100 | Groove pesado |
| R&B | 60-90 | Smooth, groove |
| Reggae | 80-110 | Laid-back |
| Bossa Nova | 90-110 | Suave, sincopado |
| Pop | 100-130 | Dançante, catchy |
| Rock | 110-140 | Energético |
| Funk | 90-120 | Groovy, sincopado |
| House | 120-130 | 4-on-floor, dançante |
| Techno | 120-135 | Hipnótico, repetitivo |
| Trance | 130-145 | Energético, build-ups |
| Drum & Bass | 160-180 | Muito rápido, breaks |
| Dubstep | 140 (half-time 70) | Pesado, wobbly |
| Metal | 140-200+ | Agressivo, rápido |

---

**Documento criado em:** 2025-11-16
**Versão:** 1.0
**Autor:** Sistema SongComposer AI
**Licença:** Apache 2.0

---

## 🎵 Próximos Passos

1. ✅ **Implementar os agentes** (ver `IMPLEMENTATION.py`)
2. ✅ **Testar com exemplos reais**
3. ✅ **Integrar com Suno v5 API**
4. ✅ **Coletar feedback e iterar**
5. ✅ **Expandir knowledge base com mais gêneros**
6. ✅ **Adicionar capacidade de aprender com preferências do usuário**

**Boa composição! 🎼🚀**
